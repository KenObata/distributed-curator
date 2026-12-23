# fasttext_scoring.py - fastText quality (JVM) + language-ID (Python) scoring
"""fastText-based scoring: DCLM quality classifier and language identification.

Quality scoring runs only on the JVM (``compute_fasttext_quality_scores_jvm``):
the Scala UDF loads the converted model once per *executor*; see
docs/fasttext.md.

Language ID stays on the official ``fasttext`` Python bindings inside a
pandas_udf, because lid.176 uses hierarchical softmax, which the JVM scorer
does not support. That loads the model once per *Python worker process*;
Spark starts one worker per concurrent task slot, so the model is copied per
slot (negligible for the ~917 KB lid.176.ftz).

Semantics are copied from DCLM's ``classify_fasttext_hq_prob``
(baselines/mappers/enrichers/quality_prediction_enrichers_calc_fasttext.py),
verified against the repo at PR-5 time:

- Text is normalized with ``" ".join(content.strip().splitlines())``. Note
  this is NOT ``replace("\\n", " ")``: ``str.splitlines()`` also breaks on
  \\v, \\f, \\r, \\x1c-\\x1e, \\x85, U+2028 and U+2029. fastText's predict()
  rejects embedded newlines, so some normalization is mandatory; we match
  theirs exactly rather than inventing our own.
- The quality score is read from the TOP prediction only (``k=1``) and
  inverted when that label is the negative class:
  ``hq = 1 - p if label == negative else p``. The JVM scorer computes this
  inverted form, as DCLM does, to keep score-agreement analysis exact.

Columns (see also the DCLM key aliases handled by the pool I/O layer):
- ``q_ft_score``   double  - P(high quality); DCLM key
  ``fasttext_oh_eli5_vs_rw_v2_prob``, reference threshold 0.018112
- ``q_lid_lang``   string  - top language label, ``__label__`` prefix stripped
- ``q_lid_score``  double  - that label's probability
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

import pyspark.sql.functions as F
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

from distributed_curator.quality.config import FastTextConfig

if TYPE_CHECKING:
    import fasttext

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

QUALITY_SCORE_COLUMN = "q_ft_score"
LID_LANG_COLUMN = "q_lid_lang"
LID_SCORE_COLUMN = "q_lid_score"

_LID_STRUCT_COLUMN = "_q_lid_struct"
_LABEL_PREFIX = "__label__"

# Model cache, keyed by path. Populated lazily inside the UDF so it lives in
# the executor's Python worker process (one entry per process — the 28-copies
# caveat in this module's docstring).
_MODEL_CACHE: dict = {}
_JVM_QUALITY_UDF_NAME = "fasttext_quality_score"


def _load_model(model_path: str) -> fasttext.FastText._FastText:
    """Load (and cache) a fastText model in this worker process."""
    model = _MODEL_CACHE.get(model_path)
    if model is None:
        import fasttext

        model = fasttext.load_model(model_path)
        _MODEL_CACHE[model_path] = model
    return model


def _jvm(spark: SparkSession):
    """``spark._jvm`` narrowed from ``JVMView | None`` (always set on a live session)."""
    jvm = spark._jvm
    assert jvm is not None, "SparkSession has no JVM gateway"
    return jvm


def normalize_text(content: str) -> str:
    """DCLM-verbatim input normalization (see module docstring).
    NOTE:
    - this is Oracle, mirroring DCLM's classify_fasttext_hq_prob
    """
    trimed_leading_training_whitespace = content.strip()
    return " ".join(trimed_leading_training_whitespace.splitlines())


def score_language(model: fasttext.FastText._FastText, content: str) -> tuple[str, float]:
    """
    Top language label (prefix stripped) and its probability.

    Note:
    - Why not `model.predict(normalize_text(content))` ?
      - fastText 0.9.3's predict() has a bug np.array(probs, copy=False)
      - this fails on numpy 2. This should use np.asarray(probs)
    """
    on_unicode_error: str = "strict"
    top_k: int = 1  # Return only the most likely language
    min_probability: float = 0.0
    fasttext_cpp_format: str = normalize_text(content) + "\n"  # mirror their + "\n"

    predictions: list[tuple[float, str]] = model.f.predict(
        fasttext_cpp_format, top_k, min_probability, on_unicode_error
    )
    probability, label = predictions[0]  # never empty: min_probability=0.0 always returns the top label

    if label.startswith(_LABEL_PREFIX):
        label = label[len(_LABEL_PREFIX) :]
    return label, probability


def _validate(df: DataFrame, text_column: str, new_columns: list[str]) -> None:
    if text_column not in df.columns:
        raise ValueError(f"text_column '{text_column}' not found in DataFrame columns: {df.columns}")
    collisions = [c for c in new_columns if c in df.columns]
    if collisions:
        raise ValueError(f"Output/scratch columns already exist on input DataFrame: {collisions}")


def compute_fasttext_quality_scores_jvm(
    df: DataFrame, text_column: str = "text", config: FastTextConfig | None = None
) -> DataFrame:
    """JVM path: register the Scala UDF and append ``q_ft_score``.

    The Scala side loads one FastTextScorer per executor on first call
    (FastTextScorerWrapper) and applies DCLM normalization itself.

    config.quality_artifact_dir contains:
    - manifest.json
    - vocab.txt
    - labels.txt
    - input_matrix.f32
    - output_matrix.f32
    """
    if config is None or not config.quality_artifact_dir:
        raise ValueError("config.quality_artifact_dir must be set to score quality")
    # text_column must exist and q_ft_score must not already exist.
    _validate(df, text_column, [QUALITY_SCORE_COLUMN])

    artifact_dir: str = os.path.normpath(config.quality_artifact_dir)  # remove ./ or ../
    if not os.path.isabs(artifact_dir):
        # because driver and executor has different working dir.
        raise ValueError(f"config.quality_artifact_dir must be an absolute path, got '{config.quality_artifact_dir}'")

    spark: SparkSession = df.sparkSession
    # Idempotent: re-registering the same name just replaces the function.
    _jvm(spark).fasttext.FastTextQualityUDF.registerUdf(spark._jsparkSession)

    logger.info(
        f"fastText quality scoring (jvm path) on text_column='{text_column}', "
        f"artifact_dir='{config.quality_artifact_dir}'"
    )
    return df.withColumn(
        QUALITY_SCORE_COLUMN,
        F.call_function(
            _JVM_QUALITY_UDF_NAME,
            F.col(text_column).cast("binary"),  # Spark already holds text_column in UTF bytes, this is relabling
            F.lit(artifact_dir),
        ),
    )


def compute_language_scores(
    df: DataFrame,
    text_column: str = "text",
    config: FastTextConfig | None = None,
) -> DataFrame:
    """Append ``q_lid_lang`` and ``q_lid_score`` using a fastText LID model.

    NULL text -> NULL in both columns.

    NOTE:
      - this is Oracle, so it's called only from pytest unit test.
    """
    config = config or FastTextConfig()
    if not config.lid_model_path:
        raise ValueError("config.lid_model_path must be set to score language")
    _validate(df, text_column, [LID_LANG_COLUMN, LID_SCORE_COLUMN, _LID_STRUCT_COLUMN])

    import pandas as pd
    from pyspark.sql.functions import pandas_udf

    model_path = config.lid_model_path
    schema = StructType(
        [
            StructField(LID_LANG_COLUMN, StringType(), True),
            StructField(LID_SCORE_COLUMN, DoubleType(), True),
        ]
    )

    @pandas_udf(schema)
    def lid_udf(texts):
        model = _load_model(model_path)
        rows = []
        for text in texts:
            if isinstance(text, str):
                rows.append(score_language(model, text))
            else:
                rows.append((None, None))
        return pd.DataFrame(rows, columns=[LID_LANG_COLUMN, LID_SCORE_COLUMN])  # ty: ignore[invalid-argument-type]  # false positive: list[str] vs pandas SequenceNotStr

    logger.info(f"fastText language ID (oracle path) on text_column='{text_column}'")
    df = df.withColumn(_LID_STRUCT_COLUMN, lid_udf(F.col(text_column)))
    df = df.withColumn(LID_LANG_COLUMN, F.col(_LID_STRUCT_COLUMN)[LID_LANG_COLUMN])
    df = df.withColumn(LID_SCORE_COLUMN, F.col(_LID_STRUCT_COLUMN)[LID_SCORE_COLUMN])
    return df.drop(_LID_STRUCT_COLUMN)
