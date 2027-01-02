# url_removal_test.py - unit tests for DCLM's URL removal
"""Parity, contract and quirk tests for compute_url_removal.

1. Parity against DCLM (golden): fixtures/url_removal_golden.json holds real DCLM-Pool texts and hand-made edge cases
   with the output of DCLM's OFFICIAL url_removal_modifier (mlfoundations/dclm @ 361714b), produced by
   scripts/generate_url_removal_fixtures.py. ``expected`` is None where DCLM drops the document.
2. Contract: the scorer adds one column, drops no rows, and keeps a NULL text NULL.
3. Quirks: DCLM's TLD (top-level domain) gate, case sensitivity and IPv4 removal, each pinned by name.
4. Parity against the Spark regex (generated texts): on seeded generated texts, the Scala scan UDF gives
   exactly the output of the Spark regex it replaced (the regex is the reference already proven equal to DCLM).
"""

from __future__ import annotations

import json
import os
import random
import re
from collections.abc import Callable

import pyspark.sql.functions as F
import pytest
from pyspark.sql import Column, DataFrame, Row, SparkSession

from distributed_curator.quality.url_removal import (
    TEXT_NO_URL_COLUMN,
    _build_gate_pattern,
    _build_ipv4_pattern,
    _build_tld_alternation,
    _build_url_pattern,
    _load_tlds,
    compute_url_removal,
)

FIXTURE_PATH: str = os.path.join(os.path.dirname(__file__), "fixtures", "url_removal_golden.json")

# -------------------- const for spark regex parity --------------------
# Fixed seed, so a failing generated text can be reproduced.
GENERATED_TEXT_SEED: int = 20270101
# Enough texts to hit each fragment combination many times, small enough for a local Spark run.
GENERATED_TEXT_COUNT: int = 3000
# Fragments per generated text (inclusive range).
MIN_FRAGMENTS_PER_TEXT: int = 3
MAX_FRAGMENTS_PER_TEXT: int = 12
# Real TLDs sampled into generated URLs, on top of the hand-picked ones below.
SAMPLED_TLD_COUNT: int = 40
# Longer than DCLM's 256-char domain limit, to hit the cut-off.
LONG_DOMAIN_LENGTH: int = 300
# More than DCLM's 10 leading whitespace chars.
LONG_WHITESPACE_RUN: int = 12
# Mismatches shown in a failure message.
SHOWN_MISMATCHES: int = 10


def load_golden() -> list[dict]:
    with open(FIXTURE_PATH, encoding="utf-8") as fixture_file:
        return json.load(fixture_file)["cases"]


def remove_urls(spark: SparkSession, texts: list[str | None]) -> list[str | None]:
    """compute_url_removal on the texts, in order."""
    input_df: DataFrame = spark.createDataFrame(
        [(index, text) for index, text in enumerate(texts)], "id INT, text STRING"
    )
    return [row[TEXT_NO_URL_COLUMN] for row in compute_url_removal(input_df).orderBy("id").collect()]


def test_parity_against_dclm_golden_texts(spark: SparkSession) -> None:
    """
    [Parity against DCLM] Every fixture text comes out as DCLM's official output;
    an empty output is where DCLM drops the document.
    """
    cases: list[dict] = load_golden()
    outputs: list[str | None] = remove_urls(spark, [case["text"] for case in cases])

    mismatches: list[str] = []
    for case, output in zip(cases, outputs):
        expected: str = "" if case["expected"] is None else case["expected"]
        if output != expected:
            mismatches.append(f"{case['text'][:80]!r}: expected {expected[:80]!r}, got {output[:80]!r}")
    assert not mismatches, f"{len(mismatches)} texts differ from DCLM:\n" + "\n".join(mismatches[:10])


def test_scorer_adds_one_column_and_keeps_every_row(spark: SparkSession) -> None:
    input_df: DataFrame = spark.createDataFrame(
        [(1, "The docs live at example.com/guide."), (2, None), (3, "")], "id INT, text STRING"
    )

    scored_df: DataFrame = compute_url_removal(input_df)

    assert scored_df.count() == input_df.count()
    assert scored_df.columns == ["id", "text", TEXT_NO_URL_COLUMN]
    assert scored_df.filter("id = 2").collect()[0][TEXT_NO_URL_COLUMN] is None


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # gate open: "Th" is a TLD, so the URL goes
        ("The docs live at example.com/guide for now.", "The docs live at for now."),
        # gate closed: no TLD starts the text, so the URL stays
        ("Hello, the docs live at example.com/guide for now.", "Hello, the docs live at example.com/guide for now."),
        # the URL regex is case-sensitive
        ("The site EXAMPLE.COM is upper case.", "The site EXAMPLE.COM is upper case."),
        # IPv4 addresses go even with the gate closed
        ("1 server 192.168.1.10 went down.", "1 server went down."),
        # up to 10 whitespace characters before a URL go with it, newlines included
        ("The line\n\n   \n example.com\nnext", "The line\nnext"),
        # a text that is only an address ends up empty: DCLM drops the document
        ("192.168.0.1", ""),
    ],
)
def test_dclm_quirks(spark: SparkSession, text: str, expected: str) -> None:
    assert remove_urls(spark, [text]) == [expected]


def build_generated_texts_for_spark_regex_parity() -> list[str]:
    """Seeded texts mixing URLs, whitespace, word chars after TLDs and non-URL dots."""
    rng: random.Random = random.Random(GENERATED_TEXT_SEED)
    real_tlds: list[str] = rng.sample(_load_tlds(), SAMPLED_TLD_COUNT)
    tlds: list[str] = [*real_tlds, "com", "co", "coop", "org", "COM", "xn--p1ai", "xn\\-\\-p1ai"]
    schemes: list[str] = ["", "", "http://", "https://", "ftp://", "HTTP://", "https:/"]
    domains: list[str] = ["a", "www.example", "x-y_z", "a.b.c", "user@host", "9", "d" * LONG_DOMAIN_LENGTH]
    # Word chars after a TLD (_, 2, superscript two, e-acute) must block the match; the rest must not.
    tld_followers: list[str] = [
        "",
        "/",
        "/p?x=1&y=(2)#f",
        ".uk",
        ".",
        "_",
        "2",
        "\u00b2",
        "\u00e9",
        "\U0001f600",
        "!",
        "-",
    ]
    # Python whitespace includes the ideographic space, NBSP and the 0x1c separator.
    separators: list[str] = [" ", " ", "  ", "\t", "\n", "\u3000", "\u00a0", "\u001c", " " * LONG_WHITESPACE_RUN]
    words: list[str] = [
        "alpha",
        "beta",
        "\u65e5\u672c\u8a9e",
        "caf\u00e9",
        "end.",
        "a.compiler",
        " .com",
        "http://.com/x",
        "..",
        "v1.2.3",
    ]
    addresses: list[str] = ["192.168.1.10", "http://10.0.0.1/x", "1.2.3"]
    # "The" opens the gate ("th" is a TLD); "Hello" keeps it closed.
    openers: list[str] = ["The ", "The ", "The ", "Hello ", ""]

    def url() -> str:
        return rng.choice(schemes) + rng.choice(domains) + "." + rng.choice(tlds) + rng.choice(tld_followers)

    fragment_makers: list[Callable[[], str]] = [url, url, lambda: rng.choice(words), lambda: rng.choice(addresses)]
    texts: list[str] = []
    for _ in range(GENERATED_TEXT_COUNT):
        fragment_count: int = rng.randint(MIN_FRAGMENTS_PER_TEXT, MAX_FRAGMENTS_PER_TEXT)
        pieces: list[str] = [rng.choice(openers)]
        for _ in range(fragment_count):
            pieces.append(rng.choice(fragment_makers)())
            pieces.append(rng.choice(separators))
        texts.append("".join(pieces))
    return texts


def test_parity_against_spark_regex_generated_texts(spark: SparkSession) -> None:
    """
    [Parity against the Spark regex] compute_url_removal (Scala scan UDF) == the Spark regex it replaced,
    on every generated text.
    The regex path is rebuilt here from the private pattern builders, exactly as it shipped before the UDF.
    """
    texts: list[str] = build_generated_texts_for_spark_regex_parity()
    input_df: DataFrame = spark.createDataFrame(
        [(index, text) for index, text in enumerate(texts)], "id INT, text STRING"
    )
    text_col: Column = F.col("text")
    regex_after_urls: Column = F.when(
        text_col.rlike(_build_gate_pattern()), F.regexp_replace(text_col, _build_url_pattern(), "")
    ).otherwise(text_col)
    regex_output: Column = F.regexp_replace(regex_after_urls, _build_ipv4_pattern(), "")

    rows: list[Row] = (
        compute_url_removal(input_df)
        .withColumn("regex_output", regex_output)
        .select("id", "text", TEXT_NO_URL_COLUMN, "regex_output")
        .orderBy("id")
        .collect()
    )

    mismatches: list[str] = [
        f"{row['text']!r}:\n  scan : {row[TEXT_NO_URL_COLUMN]!r}\n  regex: {row['regex_output']!r}"
        for row in rows
        if row[TEXT_NO_URL_COLUMN] != row["regex_output"]
    ]
    assert not mismatches, f"{len(mismatches)} of {len(rows)} texts differ:\n" + "\n".join(
        mismatches[:SHOWN_MISMATCHES]
    )


def test_tld_trie_is_exactly_dclm_pattern() -> None:
    """The implemented trie builder emits the same regex as DCLM's retrie for the real TLD list."""
    trie_module = pytest.importorskip("retrie.trie")
    tld_literals: list[str] = sorted({re.escape(tld) for tld in _load_tlds()})
    expected_output: str = "(?:" + trie_module.Trie(*tld_literals).pattern() + ")"

    assert _build_tld_alternation() == expected_output
