package fasttext

import java.nio.file.{Path, Paths}
import java.util.concurrent.atomic.AtomicReference

/**
 * One FastTextScorer per JVM (= per Spark executor); exactly one model dir per run.
 *
 * Why a holder with a lazy val instead of compareAndSet(load): Every thread may build a ScorerPerExecutor (cheap);
 * compareAndSet installs only the first. FastTextScorer itself is built once, inside the installed one's lazy val.
 */
object FastTextScorerWrapper {

  final private class ScorerPerExecutor(val artifactDir: String) {
    /*
    Args:
    - artifactDir: Use val when code outside the class needs to read the value.
     */
    lazy val scorerPerExecutor: FastTextScorer = FastTextScorer.forQualityModel(artifactDir)
  }

  /* Why AtomicReference?
  Without AtomicReference, two threads could both see that the entry is missing at the same moment,
    and each would create its own ScorerPerExecutor, which means the model gets loaded twice.
  compareAndSet lets exactly one thread install the (cheap) ScorerPerExecutor, even when threads call it at the same time.
  lazy val then does the slow load exactly once (Scala lazy vals are thread-safe).
   */
  private val scorerPerExecutorPointer = new AtomicReference[ScorerPerExecutor]()

  def qualityScorer(absolutePathNormalized: String): FastTextScorer = {
    /* This is called in the UDF for each row as follows:
      val qualityScorer: FastTextScorer = FastTextScorerWrapper.qualityScorer(artifactDir)
    Args:
        - absolutePathNormalized: absolute path and normalized by removing prefix path like ./
          ex) `/src/test/resources/fasttext/tiny_quality`
     */
    // Step1: check if it's first time for this executor.
    var scorerPerExecutorInstance: ScorerPerExecutor = scorerPerExecutorPointer.get
    if (scorerPerExecutorInstance == null) {
      // Step2: insntaitate ScorerPerExecutor for the first thread per executor.
      scorerPerExecutorPointer.compareAndSet(null, new ScorerPerExecutor(absolutePathNormalized))

      // Step3: assign pointer to the class instance to use lazy val scorerPerExecutor
      scorerPerExecutorInstance = scorerPerExecutorPointer.get
    }

    require(
      scorerPerExecutorInstance.artifactDir == absolutePathNormalized,
      s"this executor already serves ${scorerPerExecutorInstance.artifactDir}; refusing a second model dir $absolutePathNormalized"
    )

    scorerPerExecutorInstance.scorerPerExecutor
  }

}
