"""DCLM's line-level cleanup: remove boilerplate lines, report the share of words removed.

Port of uppercase_ratio_line_modifier, numeric_ratio_line_modifier,
counter_line_modifier, line_length_modifier and substring_line_modifier from
mlfoundations/dclm ``baselines/mappers/modifiers.py``, plus the word counts
behind word_removal_ratio_filter. Parity is pinned by
test/unit_test/quality_line_cleanup_test.py against DCLM's own code.

DCLM runs this after the document-level heuristics and before fastText. The
scorer adds two columns and drops no rows:

- ``text_clean``: the cleaned text, to pass to fastText as ``text_column``
- ``q_line_removed_word_frac``: removed words / words before (1.0 when nothing
  is left; null for null text)

The document-level drop is a FilterStep:
``q_line_removed_word_frac <= LineCleanupConfig.DCLM_MAX_REMOVED_WORD_RATIO``.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Iterator
from itertools import repeat
from typing import Callable

import pandas as pd
import pyspark.sql.functions as F
from pyspark.sql import DataFrame

from distributed_curator.quality.config import BannedPhrase, LineCleanupConfig, PhraseLocation

TEXT_CLEAN_COLUMN: str = "text_clean"
REMOVED_WORD_FRAC_COLUMN: str = "q_line_removed_word_frac"

_COUNTER_REGEX: re.Pattern = re.compile(
    r"^\W*\d(?:,|\.|\d)*(?:K|k|M|m|B|b)?\s+(?:likes|shares|comments|retweets|reposts"
    r"|quotes|bookmarks|upvotes|downvotes|downloads|views|followers)\W*$"
)


@functools.cache
def _build_or_get_regrex_patterns(banned_phrases: tuple[BannedPhrase, ...]) -> tuple[re.Pattern, ...]:
    """
    Compile substring_line_modifier's patterns: lowercased, unescaped, case-insensitive (as DCLM).
    Args:
    - banned_phrases: tuple of dataclass BannedPhrase that we remove.
      ex)
      - items-in cart
      - sign-in
      - Read more ...

    Return:
    - tuple[Pattern]:
        - we need because tuple because it's immutable and order is guaranteed.
        - also we can use tuple as part of dict (=cache) key.

    Decorator:
    - cache: cache re object for each core, python process.
      create re.compile once, and after that get cache.
    """
    patterns: list[re.Pattern] = []
    for banned_phrase in banned_phrases:
        group: str = f"(?:{banned_phrase.phrase.lower()})"
        if banned_phrase.location == PhraseLocation.PREFIX:
            patterns.append(re.compile(rf"^{group}\s?", flags=re.IGNORECASE))
        elif banned_phrase.location == PhraseLocation.SUFFIX:
            patterns.append(re.compile(rf"\s?{group}$", flags=re.IGNORECASE))
        else:
            patterns.append(re.compile(rf"\s?{group}", flags=re.IGNORECASE))
    return tuple(patterns)


def _dclm_word_count(text: str) -> int:
    """
    split_words(model='fasttext', ignore_punctuation=True): tokens starting with a letter or digit.
    We do lazy import because this library does not have fasttext as dependency.
    We don't include fasttext as dependency because it requires gcc,
    and modukes like text dedupe and heauristic do not need it.
    """
    import fasttext  # pylint: disable=import-outside-toplevel

    tokens: list[str] = fasttext.FastText.tokenize(text)
    # translate this code into C-python:
    # `sum(1 for token in fasttext.FastText.tokenize(text) if token[0].isalnum())`

    # map(func, iter_a, iter_b)   # -> func(a0, b0), func(a1, b1), func(a2, b2), ...
    first_chars: Iterator[str] = map(str.__getitem__, tokens, repeat(0))  # lazy
    return sum(map(str.isalnum, first_chars))


def _drop_lines_by_char_ratio(doc: str, char_test: Callable[[str], bool], max_ratio: float) -> str:
    """
    Drop non-empty lines whose share of characters passing ``char_test``
    exceeds ``max_ratio``.

    Args:
    - doc: one document.
    - char_test: Callable such as str.isupper, str.isdigit.
    - max_ratio: max allowable ratio of upper/digit, depends on the callable logic.

    Return:
    - cleaned doc
    """
    kept_lines: list[str] = []
    for line in doc.split("\n"):
        bad_char_count: int = sum(map(char_test, line))
        if not line or bad_char_count / len(line) <= max_ratio:
            kept_lines.append(line)

    return "\n".join(kept_lines).strip()


def _remove_banned_phrase_in_short_lines(text: str, pattern: re.Pattern, max_line_words: int) -> str:
    """
    Remove lines that contain BannedPhrase and if a line is less than max_line_words words.
    """
    kept_lines: list[str] = []
    for line in text.split("\n"):
        if len(line.split()) <= max_line_words:
            modified_line: str = pattern.sub("", line)
            if line and (not modified_line or modified_line.isspace()):
                continue
            line = modified_line
        kept_lines.append(line)
    return "\n".join(kept_lines).strip()


def dclm_line_cleanup(text: str | None, config: LineCleanupConfig) -> tuple[str | None, float | None]:
    """
    Cleaned text and the fraction of words removed
     (1.0 when nothing is left; None for null text).

    Return:
    - cleaned text
    - dropped word ratio
    """
    if not isinstance(text, str):
        return None, None
    words_before: int = _dclm_word_count(text)

    # ---------------- start dropping lines ----------------------
    # drop lines of too much upper cases
    cleaned: str = _drop_lines_by_char_ratio(text, str.isupper, config.max_uppercase_line_ratio)

    # drop lines of too much numeric cases
    cleaned = _drop_lines_by_char_ratio(cleaned, str.isdigit, config.max_numeric_line_ratio)

    # drop _COUNTER_REGEX and line less than min_line_words
    kept_lines: list[str] = []
    for line in cleaned.split("\n"):
        is_counter_line: bool = config.remove_counter_lines and bool(_COUNTER_REGEX.search(line.lower()))
        is_short_line: bool = bool(line) and len(line.split()) < config.min_line_words
        if not is_counter_line and not is_short_line:
            kept_lines.append(line)
    cleaned = "\n".join(kept_lines).strip()

    # Drop matched regrex if a line is under substring_max_line_words words
    for pattern in _build_or_get_regrex_patterns(config.banned_phrases):
        cleaned = _remove_banned_phrase_in_short_lines(cleaned, pattern, config.substring_max_line_words)

    if not cleaned or words_before == 0:
        return "", 1.0
    return cleaned, (words_before - _dclm_word_count(cleaned)) / words_before


def compute_line_cleanup(
    input_df: DataFrame, text_column: str = "text", config: LineCleanupConfig | None = None
) -> DataFrame:
    """ScorerStep fn: append text_clean and q_line_removed_word_frac. Drops no rows."""
    if config is None:
        config = LineCleanupConfig()

    @F.pandas_udf(f"{TEXT_CLEAN_COLUMN} STRING, {REMOVED_WORD_FRAC_COLUMN} DOUBLE")
    def line_cleanup_udf(texts_batch: pd.Series) -> pd.DataFrame:
        """
        Args:
        - texts_batch: one batch of docs up to spark.sql.execution.arrow.maxRecordsPerBatch
        Return:
        - StructType[STRING, DOUBLE]
        """
        results: list[tuple[str | None, float | None]] = []
        for doc in texts_batch:
            results.append(dclm_line_cleanup(text=doc, config=config))
        return pd.DataFrame(results, columns=[TEXT_CLEAN_COLUMN, REMOVED_WORD_FRAC_COLUMN])  # ty: ignore[invalid-argument-type]  # false positive

    cleanup_struct: str = "_q_line_cleanup"
    return (
        input_df.withColumn(cleanup_struct, line_cleanup_udf(F.col(text_column)))
        .withColumn(TEXT_CLEAN_COLUMN, F.col(f"{cleanup_struct}.{TEXT_CLEAN_COLUMN}"))
        .withColumn(REMOVED_WORD_FRAC_COLUMN, F.col(f"{cleanup_struct}.{REMOVED_WORD_FRAC_COLUMN}"))
        .drop(cleanup_struct)
    )
