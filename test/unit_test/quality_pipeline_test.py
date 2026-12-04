"""Unit tests for distributed_curator/quality/pipeline.py (PR-9).

- Contract: every real scorer keeps the row count; filters only drop rows.
- Filter stats: rows in / out per FilterStep, collected by the write itself.
- Both recipe shapes (analysis mode, DCLM-style cascade) run end to end on sample data.

The fastText scorer runs against the committed tiny model, so these tests need
the assembly JAR (sbt assembly), same as quality_fasttext_spark_udf_test.py.
"""

import json
from functools import partial
from pathlib import Path

import pytest
from pyspark.sql import DataFrame, SparkSession

from distributed_curator.quality.config import FastTextConfig
from distributed_curator.quality.fasttext_scoring import compute_fasttext_quality_scores_jvm
from distributed_curator.quality.heuristics import compute_heuristic_scores
from distributed_curator.quality.pipeline import (
    FilterStats,
    FilterStep,
    PipelineResult,
    ScorerStep,
    run_quality_pipeline,
)

RepoRoot: Path = Path(__file__).resolve().parents[2]
TinyArtifactDir: Path = RepoRoot / "src/test/resources/fasttext/tiny_quality"
GoldenPath: Path = RepoRoot / "test/unit_test/fixtures/fasttext_golden.json"


@pytest.fixture
def input_df(spark: SparkSession) -> DataFrame:
    """13 golden docs: (id, text)."""
    docs: list[dict] = json.loads(GoldenPath.read_text())
    return spark.createDataFrame([(i, d["text"]) for i, d in enumerate(docs)], ["id", "text"])


@pytest.fixture
def ft_config() -> FastTextConfig:
    return FastTextConfig(quality_artifact_dir=str(TinyArtifactDir))


def _noop_write(df: DataFrame) -> None:
    """Runs the plan once (one Spark job) without writing anything."""
    df.write.format("noop").mode("overwrite").save()


# ---------------------------------------------------------------- contract


@pytest.mark.parametrize("scorer_name", ["heuristics", "fasttext"])
def test_scorer_never_drops_rows(input_df: DataFrame, ft_config: FastTextConfig, scorer_name: str) -> None:
    """
    Args:
    - input_df: come from the @pytest.fixture
    - ft_config: come from the @pytest.fixture
    - scorer_name: come from parametrize
    """
    scorers = {
        "heuristics": compute_heuristic_scores,
        "fasttext": partial(compute_fasttext_quality_scores_jvm, config=ft_config),
    }
    result = run_quality_pipeline(input_df, [ScorerStep(scorer_name, scorers[scorer_name])])
    assert result.df.count() == input_df.count()


# ---------------------------------------------------------------- filter stats


def test_filter_stats_counts_each_filter(spark: SparkSession) -> None:
    """
    filter_stats() reports rows in/out per filter,
    e.g. 10 → 5 → 3.
    """
    # id 0..9; even ids are "en"; s = id / 10
    df = spark.createDataFrame([(i, "en" if i % 2 == 0 else "fr", i / 10) for i in range(10)], ["id", "lang", "s"])
    steps = [
        FilterStep("lang_en", "lang = 'en'"),  # ids 0,2,4,6,8 -> 5 rows
        FilterStep("hq", "s > 0.25"),  # s = 0.0,0.2,0.4,0.6,0.8 -> 3 rows
    ]
    result = run_quality_pipeline(df, steps, collect_filter_stats=True)
    _noop_write(result.df)

    stats = result.filter_stats()
    expect_output = [("lang_en", 10, 5), ("hq", 5, 3)]
    assert [(s.name, s.rows_in, s.rows_out) for s in stats] == expect_output
    assert stats[0].kept_ratio == pytest.approx(0.5)
    assert stats[1].kept_ratio == pytest.approx(0.6)


def test_filter_stats_fresh_per_run(spark: SparkSession) -> None:
    """Each call gets new Observations, so a second run reports its own counts."""
    df = spark.range(10)
    steps = [FilterStep("small", "id < 4")]
    for _ in range(2):
        result = run_quality_pipeline(df, steps, collect_filter_stats=True)
        _noop_write(result.df)
        assert (result.filter_stats()[0].rows_in, result.filter_stats()[0].rows_out) == (10, 4)


def test_collect_filter_stats_is_false(spark: SparkSession) -> None:
    """users set collect_filter_stats=False
    expect output is []
    """
    result = run_quality_pipeline(spark.range(10), [FilterStep("small", "id < 4")])
    assert result.filter_stats() == []
    assert result.df.count() == 4


# ---------------------------------------------------------------- recipes


def test_analysis_mode_keeps_all_rows_and_adds_scores(input_df: DataFrame, ft_config: FastTextConfig) -> None:
    """
    check that:
    - analysis mode does not reduce counts.
    - heauristic col exists in outout df.columns. ex) q_heur_word_count
    - fasttext col exists in outout df.columns. ex) q_ft_score
    """
    steps = [
        ScorerStep("heuristics", compute_heuristic_scores),
        ScorerStep("fasttext", partial(compute_fasttext_quality_scores_jvm, config=ft_config)),
    ]
    scored = run_quality_pipeline(input_df, steps).df

    assert scored.count() == input_df.count()
    assert "q_heur_word_count" in scored.columns and "q_ft_score" in scored.columns


def test_cascade_filter_rows_in_equals_prev_filter_rows_out(input_df: DataFrame, ft_config: FastTextConfig) -> None:
    """
    cascade check: each filter's rows_in equals the previous filter's rows_out
    ex) heuristics -> filter (has_words) -> fasttext -> filter by q_ft_score
    """
    steps = [
        ScorerStep("heuristics", compute_heuristic_scores),
        FilterStep("has_words", "q_heur_word_count >= 3"),
        ScorerStep("fasttext", partial(compute_fasttext_quality_scores_jvm, config=ft_config)),
        FilterStep("fasttext_high_score", "q_ft_score > 0.5"),
    ]
    result: PipelineResult = run_quality_pipeline(input_df, steps, collect_filter_stats=True)
    rows_written = result.df.count()  # the action that fills the stats

    result_stats: list[FilterStats] = result.filter_stats()
    assert len(result_stats) == 2  # has_words filter, fasttext_high_score
    has_words_stat: FilterStats = result_stats[0]
    fasttext_high_score: FilterStats = result_stats[1]
    assert has_words_stat.rows_in == input_df.count()
    assert fasttext_high_score.rows_in == has_words_stat.rows_out  # scorers between filters never drop rows
    assert fasttext_high_score.rows_out == rows_written


# ---------------------------------------------------------------- validation


def test_duplicate_step_names_raise(spark: SparkSession) -> None:
    with pytest.raises(ValueError, match="duplicates"):
        run_quality_pipeline(spark.range(1), [FilterStep("name1", "id > 0"), FilterStep("name1", "id < 9")])
