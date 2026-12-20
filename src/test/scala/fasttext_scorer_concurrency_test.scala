package fasttext

import java.util.concurrent.{Callable, ExecutorService, Executors, Future, TimeUnit}

import scala.collection.JavaConverters._

import org.scalatest.funsuite.AnyFunSuite
import java.nio.charset.StandardCharsets.UTF_8

/**
 * PR-7b gate: one FastTextScorer per executor, safely shared by many task threads. An executor is just a JVM with
 * threads, so a thread pool reproduces it; no Spark needed.
 *
 * NOTE: FastTextScorerWrapper is a JVM-wide singleton. Every test in this suite uses the same tinyDir, so the order
 * tests run in does not matter.
 */
class FastTextScorerConcurrencyTest extends AnyFunSuite {

  private val tinyDir: String = "src/test/resources/fasttext/tiny_quality"
  private val numThreads: Int = 16

  /**
   * Run `task` numCalls times across numThreads threads at once, return every result. Use generic T because:
   *   - test type 1 returns FastTextScorer
   *   - test type 2 List[Option[Double]]
   */
  private def runConcurrently[T](numCalls: Int, task: () => T): List[T] = {
    val pool: ExecutorService = Executors.newFixedThreadPool(numThreads)
    try {
      // create a list of callable functions. yield returns IndexedSeq instead of List
      val calls: IndexedSeq[Callable[T]] = for (_ <- 1 to numCalls) yield new Callable[T] {
        def call(): T = task()
      }

      // A Future is a box that holds the result once the computation is done.
      // result is extracted by _.get()
      val invekedFunctions: List[Future[T]] = pool.invokeAll(calls.asJava).asScala.toList
      invekedFunctions.map(_.get())
    } finally {
      pool.shutdown()
      pool.awaitTermination(30, TimeUnit.SECONDS)
    }
  }

  /* =========================================================================
     1. Check single FastTextScorer instance per executor
     if error happen, check `FastTextScorerWrapper.scala`: compareAndSet / lazy val
   ========================================================================= */
  test("every thread gets the same FastTextScorer instance") {
    val scorers: List[FastTextScorer] = runConcurrently(64, () => FastTextScorerWrapper.qualityScorer(tinyDir))
    // check if all threads share the same pointer to FastTextScorer within an executor
    for (scorer <- scorers) assert(scorer eq scorers(0), "more than one FastTextScorer was built")
  }

  test("different spellings such as ./ or suffix of / of the same directory share one instance") {
    val scorerA: FastTextScorer = FastTextScorerWrapper.qualityScorer(tinyDir)
    val scorerB: FastTextScorer = FastTextScorerWrapper.qualityScorer("./" + tinyDir + "/")
    assert(scorerA eq scorerB)
  }

  test("a second path, different model dir is rejected") {
    FastTextScorerWrapper.qualityScorer(tinyDir) // make sure tinyDir is installed
    val exception = intercept[IllegalArgumentException] {
      FastTextScorerWrapper.qualityScorer("src/test/resources/fasttext/other_model")
    }
    assert(exception.getMessage.contains("refusing a second model dir"))
  }

  /* =========================================================================
     2. Thread safety: shared scorer gives exactly the single-thread scores
     if error happen, check shared mutable state in FastTextScorer.score()
     or cpp_mirror/ files (every scratch array must be method-local)
   ========================================================================= */
  test("concurrent score() equals single-thread score() exactly") {
    val scorer: FastTextScorer = FastTextScorerWrapper.qualityScorer(tinyDir)
    val texts: List[String] = List(
      "explain the reason carefully because a thoughtful answer requires evidence",
      "buy cheap widgets now click here free shipping limited time offer",
      "東京 は 日本 の 首都",
      "" // empty text
    )
    val textBytes: List[Array[Byte]] = texts.map(text => text.getBytes(UTF_8))

    /* ex)
        List(
            Some(0.9928494691848755),   // good-looking text → close to 1
            Some(0.0008780360221862793),// spam-looking → close to 0
            Some(0.5...),               // a value in between (not in the golden file, so unknown)
            Some(0.7288814783096313)    // empty string: </s> alone still produces a score
        )
     */
    val expected: List[Option[Double]] = textBytes.map(scorer.score) // single-thread baseline

    /* ex)
        List(
            List(Some(0.99...), Some(0.00087...), Some(0.5...), Some(0.72...)),  // call 1 (some thread)
            List(Some(0.99...), Some(0.00087...), Some(0.5...), Some(0.72...)),  // call 2 (another thread)
            ...
            List(Some(0.99...), Some(0.00087...), Some(0.5...), Some(0.72...))   // call 500
        )
     */
    val results: List[List[Option[Double]]] = runConcurrently(500, () => textBytes.map(scorer.score))

    results.foreach(r => assert(r == expected)) // exact ==, no tolerance
  }

}
