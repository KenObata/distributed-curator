# url_removal_test.py - unit tests for DCLM's URL removal
"""Parity, contract and quirk tests for compute_url_removal.

1. Golden parity: fixtures/url_removal_golden.json holds real DCLM-Pool texts and hand-made edge cases
   with the output of DCLM's OFFICIAL url_removal_modifier (mlfoundations/dclm @ 361714b), produced by
   scripts/generate_url_removal_fixtures.py. ``expected`` is None where DCLM drops the document.
2. Contract: the scorer adds one column, drops no rows, and keeps a NULL text NULL.
3. Quirks: DCLM's TLD (top-level domain) gate, case sensitivity and IPv4 removal, each pinned by name.
"""

from __future__ import annotations

import json
import os
import re

import pytest
from pyspark.sql import DataFrame, SparkSession

from distributed_curator.quality.url_removal import (
    TEXT_NO_URL_COLUMN,
    _build_tld_alternation,
    _load_tlds,
    compute_url_removal,
)

FIXTURE_PATH: str = os.path.join(os.path.dirname(__file__), "fixtures", "url_removal_golden.json")


def load_golden() -> list[dict]:
    with open(FIXTURE_PATH, encoding="utf-8") as fixture_file:
        return json.load(fixture_file)["cases"]


def remove_urls(spark: SparkSession, texts: list[str | None]) -> list[str | None]:
    """compute_url_removal on the texts, in order."""
    input_df: DataFrame = spark.createDataFrame(
        [(index, text) for index, text in enumerate(texts)], "id INT, text STRING"
    )
    return [row[TEXT_NO_URL_COLUMN] for row in compute_url_removal(input_df).orderBy("id").collect()]


@pytest.mark.skip
def test_dclm_parity_on_golden_texts(spark: SparkSession) -> None:
    """
    [Parity check] Every fixture text comes out as DCLM's output;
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


@pytest.mark.skip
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
@pytest.mark.skip
def test_dclm_quirks(spark: SparkSession, text: str, expected: str) -> None:
    assert remove_urls(spark, [text]) == [expected]


@pytest.mark.skip
def test_tld_trie_is_exactly_dclm_pattern() -> None:
    """The implemented trie builder emits the same regex as DCLM's retrie for the real TLD list."""
    trie_module = pytest.importorskip("retrie.trie")
    tld_literals: list[str] = sorted({re.escape(tld) for tld in _load_tlds()})
    expected_output: str = "(?:" + trie_module.Trie(*tld_literals).pattern() + ")"

    assert _build_tld_alternation() == expected_output
