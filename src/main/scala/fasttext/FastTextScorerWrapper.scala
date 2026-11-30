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
    lazy val scorerPerExecutor: FastTextScorer = FastTextScorer.forQualityModel(artifactDir)
  }

  /* Why AtomicReference?
  Without AtomicReference, two threads could both see that the entry is missing at the same moment,
    and each would create its own ScorerPerExecutor, which means the model gets loaded twice.
  compareAndSet lets exactly one thread install the (cheap) ScorerPerExecutor, even when threads call it at the same time.
  lazy val then does the slow load exactly once (Scala lazy vals are thread-safe).
   */
  private val scorerPerExecutorPointer = new AtomicReference[ScorerPerExecutor]()

  def qualityScorer(artifactDir: String): FastTextScorer = {
    /*
    Args:
        - artifactDir: relative path ex) `.src/test/resources/fasttext/tiny_quality`
     */
    val absolutePath: Path             = Paths.get(artifactDir).toAbsolutePath
    val absolutePathNormalized: String = absolutePath.normalize.toString // normalize() removes ./ or ../

    // Every thread may build a ScorerPerExecutor (cheap); compareAndSet installs only the first.
    // FastTextScorer itself is built once, inside the installed one's lazy val.
    scorerPerExecutorPointer.compareAndSet(null, new ScorerPerExecutor(absolutePathNormalized))
    val current: ScorerPerExecutor = scorerPerExecutorPointer.get
    require(
      current.artifactDir == absolutePathNormalized,
      s"this executor already serves ${current.artifactDir}; refusing a second model dir $absolutePathNormalized"
    )

    current.scorerPerExecutor
  }

}
