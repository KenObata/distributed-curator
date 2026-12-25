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
from typing import Callable

import pandas as pd
import pyspark.sql.functions as F
from pyspark.sql import DataFrame

from distributed_curator.quality.config import LineCleanupConfig

TEXT_CLEAN_COLUMN: str = "text_clean"
REMOVED_WORD_FRAC_COLUMN: str = "q_line_removed_word_frac"

_COUNTER_REGEX: re.Pattern = re.compile(
    r"^\W*\d(?:,|\.|\d)*(?:K|k|M|m|B|b)?\s+(?:likes|shares|comments|retweets|reposts"
    r"|quotes|bookmarks|upvotes|downvotes|downloads|views|followers)\W*$"
)
_SUBSTRING_LOCATIONS: frozenset[str] = frozenset({"any", "prefix", "suffix"})


@functools.cache
def _substring_patterns(banned_substrings: tuple[tuple[str, str], ...]) -> tuple[re.Pattern, ...]:
    """Compile substring_line_modifier's patterns: lowercased, unescaped, case-insensitive (as DCLM)."""
    patterns: list[re.Pattern] = []
    for substring, location in banned_substrings:
        if location not in _SUBSTRING_LOCATIONS:
            raise ValueError(f"location must be one of {sorted(_SUBSTRING_LOCATIONS)}, got {location!r}")
        group: str = f"(?:{substring.lower()})"
        if location == "prefix":
            patterns.append(re.compile(rf"^{group}\s?", re.I))
        elif location == "suffix":
            patterns.append(re.compile(rf"\s?{group}$", re.I))
        else:
            patterns.append(re.compile(rf"\s?{group}", re.I))
    return tuple(patterns)


def _dclm_word_count(text: str) -> int:
    """
    split_words(model='fasttext', ignore_punctuation=True): tokens starting with a letter or digit.
    We do lazy import because this library does not have fasttext as dependency.
    We don't include fasttext as dependency because it requires gcc,
    and modukes like text dedupe and heauristic do not need it.
    """
    import fasttext  # pylint: disable=import-outside-toplevel

    return sum(1 for token in fasttext.FastText.tokenize(text) if token[0].isalnum())


def _drop_lines_by_char_ratio(text: str, char_test: Callable[[str], bool], max_ratio: float) -> str:
    """Drop non-empty lines whose share of characters passing ``char_test`` exceeds ``max_ratio``."""
    kept_lines: list[str] = [
        line for line in text.split("\n") if not line or sum(char_test(char) for char in line) / len(line) <= max_ratio
    ]
    return "\n".join(kept_lines).strip()


def _remove_substring(text: str, pattern: re.Pattern, max_line_words: int) -> str:
    """substring_line_modifier with remove_substring_only=True."""
    kept_lines: list[str] = []
    for line in text.split("\n"):
        if len(line.split()) <= max_line_words:
            modified_line: str = pattern.sub("", line)
            if line and (not modified_line or modified_line.isspace()):
                continue
            line = modified_line
        kept_lines.append(line)
    return "\n".join(kept_lines).strip()


def dclm_line_cleanup(text: str | None, config: LineCleanupConfig | None = None) -> tuple[str | None, float | None]:
    """Cleaned text and the fraction of words removed (1.0 when nothing is left; None for null text)."""
    if not isinstance(text, str):
        return None, None
    config = config or LineCleanupConfig()
    words_before: int = _dclm_word_count(text)
    cleaned: str = _drop_lines_by_char_ratio(text, str.isupper, config.max_uppercase_line_ratio)
    cleaned = _drop_lines_by_char_ratio(cleaned, str.isdigit, config.max_numeric_line_ratio)
    if config.remove_counter_lines:
        cleaned = "\n".join(line for line in cleaned.split("\n") if not _COUNTER_REGEX.search(line.lower())).strip()
    cleaned = "\n".join(
        line for line in cleaned.split("\n") if not line or len(line.split()) >= config.min_line_words
    )  # DCLM does not strip after this step
    for pattern in _substring_patterns(config.banned_substrings):
        cleaned = _remove_substring(cleaned, pattern, config.substring_max_line_words)
    if not cleaned or words_before == 0:
        return "", 1.0
    return cleaned, (words_before - _dclm_word_count(cleaned)) / words_before


def compute_line_cleanup(
    input_df: DataFrame, text_column: str = "text", config: LineCleanupConfig | None = None
) -> DataFrame:
    """ScorerStep fn: append text_clean and q_line_removed_word_frac. Drops no rows."""
    config = config or LineCleanupConfig()
    _substring_patterns(config.banned_substrings)  # fail fast on the driver for a bad location

    @F.pandas_udf(f"{TEXT_CLEAN_COLUMN} STRING, {REMOVED_WORD_FRAC_COLUMN} DOUBLE")
    def line_cleanup_udf(texts: pd.Series) -> pd.DataFrame:
        results: list[tuple[str | None, float | None]] = []
        for text in texts:
            results.append(dclm_line_cleanup(text, config))
        return pd.DataFrame(results, columns=[TEXT_CLEAN_COLUMN, REMOVED_WORD_FRAC_COLUMN])  # ty: ignore[invalid-argument-type]  # false positive

    cleanup_struct: str = "_q_line_cleanup"
    return (
        input_df.withColumn(cleanup_struct, line_cleanup_udf(F.col(text_column)))
        .withColumn(TEXT_CLEAN_COLUMN, F.col(f"{cleanup_struct}.{TEXT_CLEAN_COLUMN}"))
        .withColumn(REMOVED_WORD_FRAC_COLUMN, F.col(f"{cleanup_struct}.{REMOVED_WORD_FRAC_COLUMN}"))
        .drop(cleanup_struct)
    )
