# quality_line_cleanup_test.py - unit tests for the DCLM line-level cleanup
"""Parity and contract tests for dclm_line_cleanup / compute_line_cleanup.

1. Golden parity: fixtures/line_cleanup_golden.json holds real DCLM-Pool documents
   with the outputs of DCLM's OFFICIAL modifiers.py and split_words
   (mlfoundations/dclm @ 361714b), produced by
   scripts/generate_line_cleanup_fixtures.py. The generator refuses to write a
   fixture in which any of the seven rules changes no document.
2. Per-rule cases: one hand-made input per rule, same oracle, so a failure
   names the rule that broke.
3. Config: each LineCleanupConfig field changes the behavior it names.
4. Contract: the Spark scorer adds two columns and drops no rows.
"""

from __future__ import annotations

import json
import os

import pytest
from pyspark.sql import DataFrame, SparkSession

from distributed_curator.quality.config import BannedPhrase, LineCleanupConfig, PhraseLocation
from distributed_curator.quality.line_cleanup import compute_line_cleanup, dclm_line_cleanup

FIXTURE_PATH: str = os.path.join(os.path.dirname(__file__), "fixtures", "line_cleanup_golden.json")
DEFAULT_CONFIG: LineCleanupConfig = LineCleanupConfig()


def load_golden() -> list[dict]:
    with open(FIXTURE_PATH, encoding="utf-8") as fixture_file:
        return json.load(fixture_file)


def test_matches_dclm_on_golden_documents() -> None:
    mismatched_ids: list[str] = []
    for golden_doc in load_golden():
        cleaned_text, removed_frac = dclm_line_cleanup(text=golden_doc["text"], config=DEFAULT_CONFIG)
        expected: dict = golden_doc["expected"]
        if cleaned_text != expected["text_clean"] or removed_frac != pytest.approx(
            expected["q_line_removed_word_frac"]
        ):
            mismatched_ids.append(golden_doc["doc_id"])
    assert not mismatched_ids, f"{len(mismatched_ids)} documents differ from DCLM: {mismatched_ids[:10]}"


# (case name, input text, expected cleaned text, expected removed-word fraction)
DCLM_RULE_CASES: list[tuple[str, str, str, float]] = [
    ("uppercase_line", "THE CAT SAT\nthe cat sat on the mat today", "the cat sat on the mat today", 3 / 10),
    ("numeric_line", "12345\nthe cat sat on the mat", "the cat sat on the mat", 1 / 7),
    ("counter_line", "1.2K views\nthe cat sat on the mat", "the cat sat on the mat", 2 / 8),
    ("one_word_line", "Ok\nthe cat sat on the mat", "the cat sat on the mat", 1 / 7),
    # Substring removal runs after line_length_modifier, so the leftover "0" stays (as in DCLM).
    ("items_in_cart", "Items in cart 0\nthe cat sat on the mat", "0\nthe cat sat on the mat", 3 / 10),
    ("read_more_suffix", "the cat sat on the mat Read more...", "the cat sat on the mat", 2 / 8),
    ("sign_in_prefix", "Sign-in to read the cat story", "to read the cat story", 1 / 6),
    ("clean_document", "the cat sat on the mat", "the cat sat on the mat", 0.0),
]


@pytest.mark.parametrize(
    "input_text, expected_text, expected_frac",
    [case[1:] for case in DCLM_RULE_CASES],
    ids=[case[0] for case in DCLM_RULE_CASES],
)
def test_matches_dclm_per_rule(input_text: str, expected_text: str, expected_frac: float) -> None:
    cleaned_text, removed_frac = dclm_line_cleanup(text=input_text, config=DEFAULT_CONFIG)
    assert cleaned_text == expected_text
    assert removed_frac == pytest.approx(expected_frac)


def test_document_emptied_by_cleanup_counts_as_fully_removed() -> None:
    cleaned_text, dropped_word_ratio = dclm_line_cleanup(text="Sign-in", config=DEFAULT_CONFIG)
    assert cleaned_text == ""
    assert dropped_word_ratio == 1.0


def test_empty_input_counts_as_fully_removed() -> None:
    cleaned_text, dropped_word_ratio = dclm_line_cleanup("", config=DEFAULT_CONFIG)
    assert cleaned_text == ""
    assert dropped_word_ratio == 1.0


def test_null_text_gives_null_columns() -> None:
    """Like the heuristics kernel: null text gives null scores, which every FilterStep drops."""
    assert dclm_line_cleanup(None, config=DEFAULT_CONFIG) == (None, None)


def test_dclm_removed_word_ratio_constant() -> None:
    assert LineCleanupConfig.DCLM_MAX_REMOVED_WORD_RATIO == 0.05


def test_disabled_counter_rule_keeps_counter_lines() -> None:
    config: LineCleanupConfig = LineCleanupConfig(remove_counter_lines=False)
    assert dclm_line_cleanup("1.2K views\nthe cat sat on the mat", config)[0] == "1.2K views\nthe cat sat on the mat"


def test_min_line_words_is_configurable() -> None:
    config: LineCleanupConfig = LineCleanupConfig(min_line_words=1)
    assert dclm_line_cleanup("Ok\nthe cat sat on the mat", config) == ("Ok\nthe cat sat on the mat", 0.0)


def test_custom_banned_substring() -> None:
    """
    Users can add additional banned substring.
    This case checks if custom banned substring works.
    """
    input_phrase: BannedPhrase = BannedPhrase(phrase="share this", location=PhraseLocation.SUFFIX)
    config: LineCleanupConfig = LineCleanupConfig(banned_phrases=(input_phrase,))
    assert dclm_line_cleanup("the cat sat on the mat Share this", config)[0] == "the cat sat on the mat"


def test_invalid_phrase_location_raises() -> None:
    """
    Users can add additional banned substring.
    This case checks if custom banned substring fails if location does not match Enum.
    """
    with pytest.raises(TypeError, match="location"):
        BannedPhrase(phrase="share this", location="middle")  # ty: ignore[invalid-argument-type]  # deliberate wrong type


def test_scorer_adds_columns_and_keeps_every_row(spark: SparkSession) -> None:
    texts: list[str | None] = [case[1] for case in DCLM_RULE_CASES] + ["Sign-in", "", None]
    input_df: DataFrame = spark.createDataFrame([(text,) for text in texts], "text STRING")

    scored_df: DataFrame = compute_line_cleanup(input_df)

    assert scored_df.count() == len(texts)
    assert set(scored_df.columns) == {"text", "text_clean", "q_line_removed_word_frac"}
    scored_rows: dict[str, tuple[str, float]] = {
        row["text"]: (row["text_clean"], row["q_line_removed_word_frac"]) for row in scored_df.collect()
    }
    for _, input_text, expected_text, expected_frac in DCLM_RULE_CASES:
        assert scored_rows[input_text][0] == expected_text
        assert scored_rows[input_text][1] == pytest.approx(expected_frac)
