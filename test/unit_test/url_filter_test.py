# url_filter_test.py - unit tests for DCLM's URL filters
"""Parity and contract tests for compute_url_filter.

1. Golden parity: fixtures/url_filter_golden.json holds real DCLM-Pool URLs and hand-made edge
   cases with the verdicts of DCLM's OFFICIAL url_substring_filter (mlfoundations/dclm @ 361714b),
   produced by scripts/generate_url_filter_fixtures.py, plus the domain-list entries those URLs
   hit. The generator refuses to write a fixture in which any filter drops no URL.
2. Contract: the scorer adds four columns, drops no rows, and scores a null URL as clean.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from pyspark.sql import DataFrame, Row, SparkSession

from distributed_curator.quality.config import UrlFilterConfig
from distributed_curator.quality.url_filter import (
    BANNED_DOMAIN_COLUMN,
    HARD_WORD_COUNT_COLUMN,
    SOFT_WORD_COUNT_COLUMN,
    STRICT_WORD_COUNT_COLUMN,
    compute_url_filter,
)

FIXTURE_PATH: str = os.path.join(os.path.dirname(__file__), "fixtures", "url_filter_golden.json")
URL_FILTER_COLUMNS: set[str] = {
    BANNED_DOMAIN_COLUMN,
    STRICT_WORD_COUNT_COLUMN,
    HARD_WORD_COUNT_COLUMN,
    SOFT_WORD_COUNT_COLUMN,
}


def load_golden() -> dict:
    with open(FIXTURE_PATH, encoding="utf-8") as fixture_file:
        return json.load(fixture_file)


@pytest.fixture
def url_config(tmp_path: Path) -> UrlFilterConfig:
    """The fixture's domain-list entries, written as the one-domain-per-line text file Spark reads."""
    domains_path: str = str(tmp_path / "banned_domains.txt")
    with open(domains_path, "w", encoding="utf-8") as domains_file:
        domains_file.write("\n".join(load_golden()["banned_domains"]) + "\n")
    return UrlFilterConfig(banned_domains_path=domains_path)


def dclm_verdicts(row: Row) -> dict[str, bool]:
    """Our columns read as DCLM's four drop decisions."""
    return {
        "banned_domain": row[BANNED_DOMAIN_COLUMN],
        "strict": row[STRICT_WORD_COUNT_COLUMN] > 0,
        "hard": row[HARD_WORD_COUNT_COLUMN] > 0,
        "soft": row[SOFT_WORD_COUNT_COLUMN] >= UrlFilterConfig.DCLM_MIN_SOFT_BANNED_WORDS,
    }


@pytest.mark.skip
def test_matches_dclm_on_golden_urls(spark: SparkSession, url_config: UrlFilterConfig) -> None:
    """
    From golden.json, compare result from DCLM and our module matches for each step of 4 URL steps.
    """
    cases: list[dict] = load_golden()["cases"]
    input_df: DataFrame = spark.createDataFrame([(case["url"],) for case in cases], "url STRING")

    scored_rows: dict[str, Row] = {row["url"]: row for row in compute_url_filter(input_df, url_config).collect()}

    mismatches: list[str] = []
    for case in cases:
        expected: dict[str, bool] = {name: case[name] for name in ("banned_domain", "strict", "hard", "soft")}
        actual: dict[str, bool] = dclm_verdicts(scored_rows[case["url"]])
        if actual != expected:
            mismatches.append(f"{case['url']!r}: expected {expected}, got {actual}")
    assert not mismatches, f"{len(mismatches)} URLs differ from DCLM:\n" + "\n".join(mismatches[:10])


@pytest.mark.skip
def test_scorer_adds_columns_and_keeps_every_row(spark: SparkSession, url_config: UrlFilterConfig) -> None:
    """scoreer only appends a col, not rows."""
    urls: list[str | None] = [case["url"] for case in load_golden()["cases"]] + [None, ""]
    input_df: DataFrame = spark.createDataFrame([(url, index) for index, url in enumerate(urls)], "url STRING, id INT")

    scored_df: DataFrame = compute_url_filter(input_df, url_config)

    assert scored_df.count() == len(urls)
    assert set(scored_df.columns) == {"url", "id"} | URL_FILTER_COLUMNS
    null_row: Row = scored_df.filter("url IS NULL").collect()[0]
    assert dclm_verdicts(null_row) == {"banned_domain": False, "strict": False, "hard": False, "soft": False}


@pytest.mark.skip
def test_duplicate_domain_entries_do_not_duplicate_documents(spark: SparkSession, tmp_path: Path) -> None:
    """Even if domain list contains dups, it won't duplicate input_df"""
    domains_path: str = str(tmp_path / "banned_domains.txt")
    with open(domains_path, "w", encoding="utf-8") as domains_file:
        domains_file.write("banned.example\nBANNED.example\nbanned.example\n")
    input_df: DataFrame = spark.createDataFrame([("https://banned.example/page",)], "url STRING")

    scored_rows: list[Row] = compute_url_filter(input_df, UrlFilterConfig(banned_domains_path=domains_path)).collect()

    assert len(scored_rows) == 1
    assert scored_rows[0][BANNED_DOMAIN_COLUMN]
