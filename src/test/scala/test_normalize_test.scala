package fasttext

import org.scalatest.funsuite.AnyFunSuite
import java.nio.charset.StandardCharsets.UTF_8

/**
 * TextNormalizer's goal: convert paragraph into one line. TextNormalizer must match Python
 * `" ".join(text.strip().splitlines())` character for character. Expected values were produced by running that exact
 * expression in CPython 3.12.
 */
class TextNormalizerTest extends AnyFunSuite {

  /* =========================================================================
     1. Line breaks -> one space (splitlines)
   ========================================================================= */
  test("\\n, \\r and \\r\\n each become one space") {
    assert(TextNormalizer.normalize("a\nb") == "a b")
    assert(TextNormalizer.normalize("a\rb") == "a b")
    assert(TextNormalizer.normalize("a\r\nb") == "a b") // \r\n is ONE break, not two
  }

  test("blank line in the middle gives two spaces, as Python") {
    assert(TextNormalizer.normalize("a\n\nb") == "a  b")
    assert(TextNormalizer.normalize("a\r\n\r\nb") == "a  b")
  }

  test("Unicode line breaks also split") {
    assert(TextNormalizer.normalize("a\u2028b") == "a b") // line separator
    assert(TextNormalizer.normalize("a\u0085b") == "a b") // next line (NEL)
    assert(TextNormalizer.normalize("a\u001cb") == "a b") // file separator
  }

  /* =========================================================================
     2. Whitespace that is NOT a line break stays in the middle
     Note: tab is not a line break.
   ========================================================================= */
  test("tab and U+3000 are kept between words") {
    assert(TextNormalizer.normalize("a\tb") == "a\tb")
    assert(TextNormalizer.normalize("a\u3000b") == "a\u3000b")
  }

  /* =========================================================================
     3. strip(): leading/trailing whitespace removed, incl. Unicode
   ========================================================================= */
  test("leading and trailing whitespace is stripped") {
    assert(TextNormalizer.normalize("   a b  \n") == "a b")
    assert(TextNormalizer.normalize("\u3000a\u3000") == "a") // U+3000 is whitespace for strip()
  }

  /* =========================================================================
     4. Degenerate inputs
   ========================================================================= */
  test("whitespace-only and empty text become empty") {
    assert(TextNormalizer.normalize("   \n  ") == "")
    assert(TextNormalizer.normalize("") == "")
  }

  /* =========================================================================
     5. Idempotent: normalizing twice changes nothing
     Note: /u2028 means line separater
   ========================================================================= */
  test("normalize twice == normalize once") {
    val s = "  a\r\nb\n\nc\u2028d  "
    assert(TextNormalizer.normalize(TextNormalizer.normalize(s)) == TextNormalizer.normalize(s))
  }

  /* =========================================================================
     6. normalizeBytes (UTF-8 bytes in, bytes out) must match normalize (String)
   ========================================================================= */
  private val parityInputs: Seq[String] = Seq(
    "a\nb",
    "a\rb",
    "a\r\nb",
    "a\n\nb", // ASCII line breaks
    "a\u2028b",
    "a\u0085b",
    "a\u001cb", // Unicode line breaks: 3-byte, 2-byte, 1-byte
    "a\tb",
    "a\u3000b", // whitespace kept in the middle
    "   a b  \n",
    "\u3000a\u3000", // strip, incl. 3-byte U+3000
    "   \n  ",
    "",
    "\r\n", // results that become empty
    "日本語\nテキスト",
    "\uD83D\uDE00 a\r\n\uD83D\uDE00" // 3-byte and 4-byte (emoji) characters
  )

  test("normalizeBytes matches normalize, String version, on every input") {
    parityInputs.foreach { text =>
      val systemOutput: String   = new String(TextNormalizer.normalizeBytes(text.getBytes(UTF_8)), UTF_8)
      val expectedOutput: String = TextNormalizer.normalize(text)

      val inputCodePoints: String =
        text.map(character => f"U+${character.toInt}%04X").mkString(" ") // mkString(" ") is same as " ".join(...)
      assert(systemOutput == expectedOutput, s"input: $inputCodePoints")
    }
  }

}
