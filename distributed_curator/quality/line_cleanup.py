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


class _DocLines:
    """
    One document as a list of lines, with per-line counts kept aligned to the lines.

    Counts come from the Cython kernel in one pass per line and are reused by every rule:
    - upper_counts[i]: sum(map(str.isupper, lines[i]))
    - digit_counts[i]: sum(map(str.isdigit, lines[i]))
    - word_counts[i]: len(lines[i].split()), Used for a check: if a line contains more than word_counts words, don't remove.
    """

    def __init__(self, doc: str) -> None:
        from distributed_curator.quality.kernel.line_cleanup_kernel import (
            line_char_stats,  # pylint: disable=import-outside-toplevel
        )

        self.lines: list[str] = doc.split("\n")
        self.upper_counts: list[int]  #  len(self.upper_counts) == len(self.lines)
        self.digit_counts: list[int]
        self.word_counts: list[int]
        self.upper_counts, self.digit_counts, self.word_counts = line_char_stats(self.lines)

    def keep(self, kept_indexes: list[int]) -> None:
        """Keep only the lines at ``kept_indexes`` (in order), then strip like DCLM."""
        self.lines = [self.lines[i] for i in kept_indexes]
        self.upper_counts = [self.upper_counts[i] for i in kept_indexes]
        self.digit_counts = [self.digit_counts[i] for i in kept_indexes]
        self.word_counts = [self.word_counts[i] for i in kept_indexes]
        self.strip_document_and_stats()

    def _strip_bounds(self) -> tuple[int, int]:
        """
        Index range [first, last) left by DCLM's document ``.strip()``.

        On a list of lines, ``"\\n".join(lines).strip()`` drops leading and trailing lines that
        are only whitespace, then strips the start of the first kept line and the end of the
        last one. Character counts never change, because whitespace is never uppercase, a
        digit, or part of a word.
        """
        first_index: int = 0
        while first_index < len(self.lines) and not self.lines[first_index].strip():
            first_index += 1
        last_index: int = len(self.lines)
        while last_index > first_index and not self.lines[last_index - 1].strip():
            last_index -= 1
        return first_index, last_index

    def strip_document_and_stats(self) -> None:
        first_index, last_index = self._strip_bounds()
        self.lines = self.lines[first_index:last_index]
        self.upper_counts = self.upper_counts[first_index:last_index]
        self.digit_counts = self.digit_counts[first_index:last_index]
        self.word_counts = self.word_counts[first_index:last_index]
        if self.lines:
            self.lines[0] = self.lines[0].lstrip()
            self.lines[-1] = self.lines[-1].rstrip()


def _dclm_word_count(text: str) -> int:
    """
    DCLM's split_words(model='fasttext', ignore_punctuation=True) count: tokens of the fastText
    tokenizer that start with a letter or digit. Computed by the Cython kernel without calling
    fastText, so this step no longer needs the fasttext package.
    """
    from distributed_curator.quality.kernel.line_cleanup_kernel import (
        fasttext_word_count,  # pylint: disable=import-outside-toplevel
    )

    return fasttext_word_count(text)


def _drop_lines_by_char_ratio(doc: _DocLines, bad_char_counts: list[int], max_ratio: float) -> None:
    """
    Drop non-empty lines whose share of "bad" characters (uppercase or digits) exceeds ``max_ratio``.

    Args:
    - doc: the document's lines and per-line counts; updated in place.
    - bad_char_counts: doc.upper_counts or doc.digit_counts.
    - max_ratio: max allowable ratio of upper/digit.
    """
    kept_indexes: list[int] = [
        i for i, line in enumerate(doc.lines) if not line or bad_char_counts[i] / len(line) <= max_ratio
    ]
    doc.keep(kept_indexes)


def _remove_banned_phrase_in_short_lines(doc: _DocLines, pattern: re.Pattern, max_line_words: int) -> None:
    """
    In lines of at most ``max_line_words`` words, remove ``pattern``; drop a line left empty.
    A line the pattern changed gets its word count recomputed; other counts are reused.
    """
    from distributed_curator.quality.kernel.line_cleanup_kernel import (
        line_word_count,  # pylint: disable=import-outside-toplevel
    )

    kept_indexes: list[int] = []
    for i, line in enumerate(doc.lines):
        if doc.word_counts[i] <= max_line_words:
            modified_line: str = pattern.sub("", line)
            if line and (not modified_line or modified_line.isspace()):
                continue
            if modified_line != line:
                # when a banned phrase is removed, the line's text changes, so its old word count is wrong.
                # only the word count is read after this step, so the other counts are not refreshed
                doc.lines[i] = modified_line
                doc.word_counts[i] = line_word_count(modified_line)
        kept_indexes.append(i)
    doc.keep(kept_indexes)


def dclm_line_cleanup(text: str | None, config: LineCleanupConfig) -> tuple[str | None, float | None]:
    """
    Cleaned text and the fraction of words removed
     (1.0 when nothing is left; None for null text).

    The document is split into lines once and counted once per line (Cython kernel); every
    rule then works on those lists, in DCLM's order and with DCLM's strip after each step.

    Return:
    - cleaned text
    - dropped word ratio
    """
    if not isinstance(text, str):
        return None, None
    words_before: int = _dclm_word_count(text)
    doc: _DocLines = _DocLines(text)

    # ---------------- start dropping lines ----------------------
    # drop lines of too much upper cases
    _drop_lines_by_char_ratio(doc, doc.upper_counts, config.max_uppercase_line_ratio)

    # drop lines of too much numeric cases
    _drop_lines_by_char_ratio(doc, doc.digit_counts, config.max_numeric_line_ratio)

    # drop _COUNTER_REGEX lines and non-empty lines under min_line_words
    kept_indexes: list[int] = []
    for i, line in enumerate(doc.lines):
        is_counter_line: bool = config.remove_counter_lines and bool(_COUNTER_REGEX.search(line.lower()))
        is_short_line: bool = bool(line) and doc.word_counts[i] < config.min_line_words
        if not is_counter_line and not is_short_line:
            kept_indexes.append(i)
    doc.keep(kept_indexes)

    # Drop matched regex if a line is under substring_max_line_words words
    for pattern in _build_or_get_regrex_patterns(config.banned_phrases):
        _remove_banned_phrase_in_short_lines(doc, pattern, config.substring_max_line_words)

    cleaned: str = "\n".join(doc.lines)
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
