"""DCLM's URL filters: score each document by its URL against four ban lists.

Reproduces the four ``url_substring_filter`` steps at the top of DCLM's
``dclm_baseline_refinedweb.yaml`` (mlfoundations/dclm@361714b,
``baselines/mappers/filters/metadata_filters.py``), in Spark SQL only (no Python UDF):

1. banned domains: exact match of the URL's netloc, lowercased, with every "www" removed
2. strict words: any substring of the lowercased URL, after removing "-" and "."
3. hard words: whole words of the lowercased URL
4. soft words: whole words of the lowercased URL; DCLM drops the URL at 2 distinct matches

Columns added (the scorer drops no rows):
- ``q_url_banned_domain``: the netloc is in the domain list
- ``q_url_strict_word_count`` / ``q_url_hard_word_count`` / ``q_url_soft_word_count``:
  number of distinct list words found, which is what DCLM compares with ``num_banned_substrs``

DCLM filters, as FilterSteps::

    FilterStep("url_banned_domain", "NOT q_url_banned_domain")
    FilterStep("url_strict_words", "q_url_strict_word_count = 0")
    FilterStep("url_hard_words", "q_url_hard_word_count = 0")
    FilterStep("url_soft_words", f"q_url_soft_word_count < {UrlFilterConfig.DCLM_MIN_SOFT_BANNED_WORDS}")

A null URL scores as not banned (False and 0s); DCLM's pool has no null URLs.

The word lists in ``banlists/`` are copied unchanged from DCLM (MIT license). Known DCLM quirks
are kept on purpose: list entries containing "-" or "." can never match the strict list (those
characters are removed from the URL only), and "www" is removed anywhere in the netloc
("awwwards.com" becomes "aards.com").
"""

from __future__ import annotations

import functools
from importlib import resources

import pyspark.sql.functions as F
from pyspark.sql import Column, DataFrame

from distributed_curator.quality.config import UrlFilterConfig

BANNED_DOMAIN_COLUMN: str = "q_url_banned_domain"
STRICT_WORD_COUNT_COLUMN: str = "q_url_strict_word_count"
HARD_WORD_COUNT_COLUMN: str = "q_url_hard_word_count"
SOFT_WORD_COUNT_COLUMN: str = "q_url_soft_word_count"

_STRICT_WORDS_FILE: str = "refinedweb_banned_words_strict_reverse_engineered.txt"
_HARD_WORDS_FILE: str = "refinedweb_banned_words_hard_reverse_engineered.txt"
_SOFT_WORDS_FILE: str = "refinedweb_banned_words_soft_reverse_engineered.txt"

# Join key for the domain list; dropped before returning.
_NETLOC_KEY_COLUMN: str = "_url_netloc_key"

# urllib.parse.urlparse(url).netloc: the part after "//" up to the first "/", "?" or "#",
# where "//" follows an optional scheme (a letter, then letters, digits, "+", "-" or ".").
_NETLOC_REGEX: str = r"^(?:[a-z][a-z0-9+.\-]*:)?//([^/?#]*)"
# Before parsing, urlparse strips leading C0 controls and spaces, and removes tabs and line
# breaks anywhere. Only the netloc sees this; DCLM matches the word lists on the raw URL.
_URL_LEADING_CONTROL_REGEX: str = r"^[\x00-\x20]+"
_URL_UNSAFE_CHARS_REGEX: str = r"[\t\r\n]"
# DCLM ignore_chars: removed from the netloc (domain list) and from the URL (strict list).
_DOMAIN_IGNORED_REGEX: str = "www"
_STRICT_IGNORED_REGEX: str = r"[\-.]"

# (?iu): case-insensitive for all of Unicode, as DCLM's re.IGNORECASE.
_JAVA_REGEX_FLAGS: str = "(?iu)"
# Python's \b on str: a change between a word character (a letter, a number or "_") and any
# other character. Java's \b uses different word characters (ASCII only, or with (?U) also
# marks and other alphabetic symbols), so the boundary is spelled out.
_PYTHON_WORD_CHAR: str = r"[\p{L}\p{N}_]"
_PYTHON_WORD_BOUNDARY: str = (
    rf"(?:(?<={_PYTHON_WORD_CHAR})(?!{_PYTHON_WORD_CHAR})|(?<!{_PYTHON_WORD_CHAR})(?={_PYTHON_WORD_CHAR}))"
)


def _load_banned_words(file_name: str) -> list[str]:
    """One lowercased word per line, read like DCLM: file.read().splitlines() then .lower()."""
    text: str = (
        resources.files("distributed_curator.quality").joinpath("banlists").joinpath(file_name).read_text("utf-8")
    )
    return [word.lower() for word in text.splitlines()]


def _escape_java_regex(word: str) -> str:
    r"""Escape ASCII punctuation for java.util.regex; other characters are literal there.
    ex) co.uk => co\.uk
    """
    return "".join(f"\\{char}" if char.isascii() and not char.isalnum() else char for char in word)


@functools.cache
def _build_java_pattern(file_name: str, whole_words: bool) -> str:
    """
    One alternation of the list's words, longest first.

    DCLM compiles the list with retrie's trie regex, which prefers the longest word at each
    position and backtracks to shorter ones; a longest-first alternation matches the same text.
    """
    words: list[str] = sorted(set(_load_banned_words(file_name)), key=lambda word: (-len(word), word))
    alternation: str = "|".join(_escape_java_regex(word) for word in words)
    if whole_words:
        return f"{_JAVA_REGEX_FLAGS}{_PYTHON_WORD_BOUNDARY}(?:{alternation}){_PYTHON_WORD_BOUNDARY}"
    return f"{_JAVA_REGEX_FLAGS}(?:{alternation})"


def _distinct_match_count(url: Column, pattern: str) -> Column:
    """len(set(pattern.findall(url))) as in DCLM; 0 for a null URL."""
    matches: Column = F.regexp_extract_all(url, F.lit(pattern), 0)
    return F.coalesce(F.size(F.array_distinct(matches)), F.lit(0))


def compute_url_filter(input_df: DataFrame, config: UrlFilterConfig, url_column: str = "url") -> DataFrame:
    """ScorerStep fn: append the four q_url_* columns. Drops no rows."""
    url: Column = F.lower(F.col(url_column))

    # 1. domain list: broadcast, since one copy per executor is far cheaper than shuffling every
    # document's netloc. dropDuplicates keeps the left join from duplicating documents.
    banned_domains_df: DataFrame = (
        input_df.sparkSession.read.text(config.banned_domains_path)
        .select(F.lower(F.col("value")).alias(_NETLOC_KEY_COLUMN))
        .dropDuplicates([_NETLOC_KEY_COLUMN])  # if banned URL contains dups, then input_df left join dups.
        .withColumn(BANNED_DOMAIN_COLUMN, F.lit(True))
    )
    parsed_url: Column = F.regexp_replace(
        F.regexp_replace(url, _URL_LEADING_CONTROL_REGEX, ""), _URL_UNSAFE_CHARS_REGEX, ""
    )
    netloc: Column = F.regexp_replace(F.regexp_extract(parsed_url, _NETLOC_REGEX, 1), _DOMAIN_IGNORED_REGEX, "")
    scored_df: DataFrame = (
        input_df.withColumn(_NETLOC_KEY_COLUMN, F.when(url.isNotNull(), netloc))
        .join(F.broadcast(banned_domains_df), on=_NETLOC_KEY_COLUMN, how="left")
        .withColumn(BANNED_DOMAIN_COLUMN, F.coalesce(F.col(BANNED_DOMAIN_COLUMN), F.lit(False)))
        .drop(_NETLOC_KEY_COLUMN)
    )

    # 2-4. word lists
    strict_url: Column = F.regexp_replace(url, _STRICT_IGNORED_REGEX, "")
    return (
        scored_df.withColumn(
            STRICT_WORD_COUNT_COLUMN,
            _distinct_match_count(strict_url, _build_java_pattern(_STRICT_WORDS_FILE, whole_words=False)),
        )
        .withColumn(
            HARD_WORD_COUNT_COLUMN, _distinct_match_count(url, _build_java_pattern(_HARD_WORDS_FILE, whole_words=True))
        )
        .withColumn(
            SOFT_WORD_COUNT_COLUMN, _distinct_match_count(url, _build_java_pattern(_SOFT_WORDS_FILE, whole_words=True))
        )
    )
