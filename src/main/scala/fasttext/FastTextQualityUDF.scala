package fasttext

import org.apache.spark.sql.SparkSession

/**
 * Registers the SQL function used by the PySpark JVM path: this UDF calls FastTextScorerWrapper. pyspark usage:
 * fasttext_quality_score(text STRING, artifact_dir STRING) -> DOUBLE
 *
 *   - NULL text -> NULL score (row is kept, the filter step decides).
 *   - The scorer is loaded once per executor by FastTextScorerWrapper (mmap, off-heap).
 *   - Normalization (TextNormalizer) happens inside FastTextScorer, not in Python.
 *
 * Usage (PySpark):
 * {{{
 * F.call_function(
 *     _JVM_QUALITY_UDF_NAME,
 *     F.col(text_column).cast("binary"),  # bytes, not String
 *     F.lit(config.quality_artifact_dir),
 * )
 * }}}
 */
object FastTextQualityUDF {

  val UdfName: String = "fasttext_quality_score"

  private val scoreFn: (Array[Byte], String) => Option[Double] = (text: Array[Byte], artifactDir: String) =>
    /*

    Args:
    - text: one document in UTF8
    - artifactDir: absolute path

    return:
    - score: Option[Double]:
      - SparkSQL converrts UDF result option[double] as NULL if return value is None.
      - so in the UDF, return can be Option[Double] and let Spark handle convert none -> NULL
     */
    if (text == null) {
      None
    } else {
      require(artifactDir != null, "artifact_dir must not be NULL")
      val qualityScorer: FastTextScorer = FastTextScorerWrapper.qualityScorer(artifactDir)
      val score: Option[Double]         = qualityScorer.score(text)
      score
    }

  def registerUdf(spark: SparkSession): Unit = spark.udf.register(UdfName, scoreFn)
}
