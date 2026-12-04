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
from pyspark.errors import AnalysisException
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from distributed_curator.quality.config import FastTextConfig
from distributed_curator.quality.fasttext_scoring import compute_fasttext_quality_scores_jvm
from distributed_curator.quality.heuristics import compute_heuristic_scores
from distributed_curator.quality.pipeline import FilterStep, ScorerStep, run_quality_pipeline

RepoRoot: Path = Path(__file__).resolve().parents[2]
TinyArtifactDir: Path = RepoRoot / "src/test/resources/fasttext/tiny_quality"
GoldenPath: Path = RepoRoot / "test/unit_test/fixtures/fasttext_golden.json"


@pytest.fixture
def sample_df(spark: SparkSession) -> DataFrame:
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
def test_scorer_never_drops_rows(sample_df: DataFrame, ft_config: FastTextConfig, scorer_name: str) -> None:
    scorers = {
        "heuristics": compute_heuristic_scores,
        "fasttext": partial(compute_fasttext_quality_scores_jvm, config=ft_config),
    }
    result = run_quality_pipeline(sample_df, [ScorerStep(scorer_name, scorers[scorer_name])])
    assert result.df.count() == sample_df.count()


# ---------------------------------------------------------------- filter stats


def test_filter_stats_counts_each_filter(spark: SparkSession) -> None:
    # id 0..9; even ids are "en"; s = id / 10
    df = spark.createDataFrame([(i, "en" if i % 2 == 0 else "fr", i / 10) for i in range(10)], ["id", "lang", "s"])
    steps = [
        ScorerStep("double", lambda d: d.withColumn("s2", F.col("s") * 2)),
        FilterStep("lang_en", "lang = 'en'"),  # ids 0,2,4,6,8 -> 5 rows
        FilterStep("hq", "s2 > 0.5"),  # s2 = 0.0,0.4,0.8,1.2,1.6 -> 3 rows
    ]
    result = run_quality_pipeline(df, steps, collect_filter_stats=True)
    _noop_write(result.df)

    stats = result.filter_stats()
    assert [(s.name, s.rows_in, s.rows_out) for s in stats] == [("lang_en", 10, 5), ("hq", 5, 3)]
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


def test_filter_stats_empty_when_off(spark: SparkSession) -> None:
    result = run_quality_pipeline(spark.range(10), [FilterStep("small", "id < 4")])
    assert result.filter_stats() == []
    assert result.df.count() == 4


# ---------------------------------------------------------------- recipes


def test_analysis_recipe_keeps_all_rows_and_adds_scores(sample_df: DataFrame, ft_config: FastTextConfig) -> None:
    steps = [
        ScorerStep("heuristics", compute_heuristic_scores),
        ScorerStep("fasttext", partial(compute_fasttext_quality_scores_jvm, config=ft_config)),
    ]
    scored = run_quality_pipeline(sample_df, steps).df

    assert scored.count() == sample_df.count()
    assert {"q_heur_word_count", "q_ft_score"} <= set(scored.columns)


def test_cascade_recipe_filters_and_reports_funnel(sample_df: DataFrame, ft_config: FastTextConfig) -> None:
    steps = [
        ScorerStep("heuristics", compute_heuristic_scores),
        FilterStep("has_words", "q_heur_word_count >= 3"),
        ScorerStep("fasttext", partial(compute_fasttext_quality_scores_jvm, config=ft_config)),
        FilterStep("hq", "q_ft_score > 0.5"),
    ]
    result = run_quality_pipeline(sample_df, steps, collect_filter_stats=True)
    rows_written = result.df.count()  # the action that fills the stats

    has_words, hq = result.filter_stats()
    assert has_words.rows_in == sample_df.count()
    assert hq.rows_in == has_words.rows_out  # scorers between filters never drop rows
    assert hq.rows_out == rows_written


# ---------------------------------------------------------------- validation


def test_duplicate_step_names_raise(spark: SparkSession) -> None:
    with pytest.raises(ValueError, match="duplicates"):
        run_quality_pipeline(spark.range(1), [FilterStep("a", "id > 0"), FilterStep("a", "id < 9")])


def test_unknown_column_in_filter_fails_before_any_action(spark: SparkSession) -> None:
    """Spark analyzes the filter eagerly: the typo fails at run_quality_pipeline(), not at the write."""
    with pytest.raises(AnalysisException):
        run_quality_pipeline(spark.range(1), [FilterStep("typo", "q_ft_scor > 0.2")])
