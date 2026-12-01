"""Smoke test for the JVM quality-score path (PR-8a).

Scoring correctness is covered by the Scala parity tests. This only checks
the Python -> JVM wiring: Py4J registration, F.call_function, NULL handling.
"""

import json
from pathlib import Path

from pyspark.sql import SparkSession

from distributed_curator.quality.config import FastTextConfig
from distributed_curator.quality.fasttext_scoring import compute_fasttext_quality_scores_jvm

RepoRoot: Path = Path(__file__).resolve().parents[2]
TinyArtifactDir: Path = RepoRoot / "src/test/resources/fasttext/tiny_quality"
GoldenPath: Path = RepoRoot / "test/unit_test/fixtures/fasttext_golden.json"
Tolerance: float = 1e-6


def test_jvm_path_matches_golden_and_handles_null(spark: SparkSession) -> None:
    """
    ex fasttext_golden.json

    {
        "doc_id": "cc_spam",
        "text": "buy cheap widgets now click here free shipping limited time offer",
        "_derivation": "normalized='buy cheap widgets now click here free shipping limited time offer'; quality top label __label__cc p=0.9991219639778137 -> q_ft_score=1-p; lid top label __label__en p=0.5820640921592712",
        "expected": {
        "q_ft_score": 0.0008780360221862793,
        "q_lid_lang": "en",
        "q_lid_score": 0.5820640921592712
        }
    }
    """
    expected_results: list[dict] = json.loads(GoldenPath.read_text())
    expected_results_sample: list[dict] = expected_results[:2]

    # create input_df from expected_results_sample
    rows: list[tuple[int, str | None]] = [(i, doc["text"]) for i, doc in enumerate(expected_results_sample)]
    rows.append((len(expected_results_sample), None))
    input_df = spark.createDataFrame(rows, "id INT, text STRING")

    config: FastTextConfig = FastTextConfig(quality_artifact_dir=str(TinyArtifactDir))
    result: dict[int, float | None] = {
        row["id"]: row["q_ft_score"]
        for row in compute_fasttext_quality_scores_jvm(input_df, text_column="text", config=config).collect()
    }

    for i, doc in enumerate(expected_results_sample):
        assert result[i] is not None
        assert abs(result[i] - doc["expected"]["q_ft_score"]) <= Tolerance

    assert result[len(expected_results_sample)] is None
