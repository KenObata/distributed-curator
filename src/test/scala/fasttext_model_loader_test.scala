package fasttext

import java.nio.charset.StandardCharsets
import java.nio.file.{Files, Path, Paths}

import org.scalatest.funsuite.AnyFunSuite

class FastTextModelLoaderTest extends AnyFunSuite {

  private val tinyDir: Path = Paths.get("src/test/resources/fasttext/tiny_quality")
  require(Files.exists(tinyDir.resolve("manifest.json")), s"tiny model missing: ${tinyDir.toAbsolutePath}")

  /* =========================================================================
     1. Scala fasttext and fasttext_convert.py agree on the format version
   ========================================================================= */
  test("expectedFormatVersion matches FORMAT_VERSION in fasttext_convert.py") {
    val pyPath: Path     = Paths.get("distributed_curator/quality/fasttext_convert.py")
    val pySource: String = new String(Files.readAllBytes(pyPath), StandardCharsets.UTF_8)
    val pattern          = """(?m)^FORMAT_VERSION\s*=\s*(\d+)""".r
    val pyVersion: Int = pattern
      .findFirstMatchIn(pySource)
      .map(_.group(1).toInt)
      .getOrElse(fail(s"FORMAT_VERSION not found in $pyPath"))

    assert(FastTextModelLoader.expectedFormatVersion == pyVersion)
  }

  /* =========================================================================
     2. A manifest with another version is rejected at load time
   ========================================================================= */
  test("load fails when manifest format_version differs") {
    val tmpDir: Path = Files.createTempDirectory("tiny_quality_v2")
    Files.list(tinyDir).forEach(f => Files.copy(f, tmpDir.resolve(f.getFileName)))

    val manifestPath: Path = tmpDir.resolve("manifest.json")
    val original: String   = new String(Files.readAllBytes(manifestPath), StandardCharsets.UTF_8)
    val bumped: String     = original.replaceFirst("\"format_version\":\\s*\\d+", "\"format_version\": 2")
    assert(bumped != original, "format_version key not found in manifest")
    Files.write(manifestPath, bumped.getBytes(StandardCharsets.UTF_8))

    val e = intercept[IllegalArgumentException] {
      FastTextModelLoader.load(tmpDir.toString)
    }
    assert(e.getMessage.contains("format_version=2"))
  }

  /* =========================================================================
     3. The real tiny model still loads
   ========================================================================= */
  test("load succeeds for the committed tiny model") {
    FastTextModelLoader.load(tinyDir.toString)
  }

}
