package fasttext

import java.nio.file.{Files, Path, Paths}
import java.util.{Iterator => JavaIterator}
import scala.collection.JavaConverters._

import com.fasterxml.jackson.databind.ObjectMapper
import org.scalatest.funsuite.AnyFunSuite
import com.fasterxml.jackson.databind.{JsonNode, ObjectMapper}
import java.nio.charset.StandardCharsets.UTF_8

/**
 * Parity gate for PR-7a: Scala scorer vs the official fastText (C++ via Python) oracle.
 *
 * Expected values: test/unit_test/fixtures/fasttext_golden.json (PR-5, shared with the Python test). Model:
 * src/test/resources/fasttext/tiny_quality/ = PR-6 converter output of tiny_quality_model.bin. Missing inputs FAIL the
 * suite (never skip) — see the PR-3b silent-skip incident.
 */
class FastTextScorerParityTest extends AnyFunSuite {

  private val Tolerance = 1e-6

  // because golden.json is outside of sbt path, use Paths
  private val goldenPath: Path = Paths.get("test/unit_test/fixtures/fasttext_golden.json")
  require(Files.exists(goldenPath), s"golden fixtures not found: ${goldenPath.toAbsolutePath}")

  private val manifestPath: Path = Paths.get("src/test/resources/fasttext/tiny_quality/manifest.json")
  // FYI: dist is python build output, target is sbt build output.
  require(manifestPath != null, "converted tiny model missing: src/test/resources/fasttext/tiny_quality/")
  private val artifactDir: String = manifestPath.getParent.toString

  private lazy val scorer: FastTextScorer = FastTextScorer.forQualityModel(artifactDir)

  val goldenJsonBytes: Array[Byte] = Files.readAllBytes(goldenPath)
  // json byte to tree node structure
  val goldenJacksonNode: JsonNode                = new ObjectMapper().readTree(goldenJsonBytes)
  val goldenNodeIterator: JavaIterator[JsonNode] = goldenJacksonNode.elements()
  private val goldennNodes: List[JsonNode]       = goldenNodeIterator.asScala.toList

  test("golden file is not empty") {
    assert(goldennNodes.nonEmpty)
  }

  goldennNodes.foreach { doc =>
    val docId: String    = doc.get("doc_id").asText()
    val text: String     = doc.get("text").asText()
    val expected: Double = doc.get("expected").get("q_ft_score").asDouble()

    test(s"parity q_ft_score: $docId") {
      val result: Option[Double] = scorer.score(text.getBytes(UTF_8))
      assert(result != None, s"$docId: score returned None")
      val actual: Double = result.get
      val diff: Double   = math.abs(actual - expected)
      assert(diff <= Tolerance, s"$docId: scala=$actual oracle=$expected diff=$diff text=${text.take(60)}")
    }
  }

}
