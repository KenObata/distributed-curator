package urlremoval

import org.apache.spark.sql.SparkSession
import scala.collection.JavaConverters._ // for .asScala.toArray

/*
Big picture:
- tldLiterals: driver -> Executor. Tasks copy tldLiterals from executors.
- Trie: we want to use this per task, not per row. create from tldLiterals

Usage:
    input_df.withColumn(
        TEXT_NO_URL_COLUMN,
        F.regexp_replace(
            # 1. UDF - URL removal
            F.when(
                gate_condition,
                F.call_function(
                    URL_REMOVAL_UDF_NAME,
                    text_col_obj,  # text=text
                ),
            ).otherwise(text_col_obj),
            # 2. further remove ipv4
            _build_ipv4_pattern(),
            "",
        ),
    )
 */
object UrlRemovalUDF {

  val UdfName: String = "url_removal"

  // extends define I/O of apply() - apply acts like a function in class
  final private class RemoveClass(tldLiterals: java.util.List[String]) extends (String => String) with Serializable {
    /*
    Why class, not a lambda function?
    As Big picture shows, tldTrie is per task, not per row. So we need to declare tldTrie.
    But lambda fn cannot hold a field val.
    Also both def fn and lambda fn are called per df row. Once called, tldTrie is materialized.

    In Spark, class instantiation happens only once per task (= spark partition), and
     in each row loop, class instance is used per row.
    Because of this, With class, tldTrie can live across row because instance is created per task, not per row.

    Why with Serializable type?
    - this class instance is instanced in registerUdf at Driver.
    - Driver needs to send this class obj to executors so it needs Serializable as type.

    About extends: this class acts like a function
        Ags:
        - tldLiterals: sent from driver to each executor and task copies from executor.
        Returns:
        - updatedText: String: URL is removed from doc.
     */
    @transient lazy val tldTrie: TldTrie = TldTrie.buildTrie(tldLiterals.asScala.toArray[String])

    // apply is called by pyspark F.call_function(text_col_obj) for each row.
    def apply(doc: String): String = UrlScanner.removeUrls(doc, tldTrie)
  }

  def registerUdf(spark: SparkSession, tldLiterals: java.util.List[String]): Unit = {
    /* registerUdf once, on the driver as declaration of UDF. So RemoveClass is only instantiated once.
  And instance RemoveClass is serialized and sent from driver -> executors
  At task runtime, each task deserializes its own copy of RemoveClass from executors -> task instance, tldLiterals included.

  Note:
  - we can't declade Array[String] to tldLiterals because python sends java.util.List.
  - we need to instantiate removeFn in driver side because removeFn defined elsewhere in the object
    can't access tldLiterals, so we need to pass tldLiterals to class here.
     */
    val removeInstance: RemoveClass = new RemoveClass(tldLiterals) // Driver obj
    spark.udf.register(UdfName, removeInstance) // via network, driver-> executor receives serialized removeInstance
  }

}
