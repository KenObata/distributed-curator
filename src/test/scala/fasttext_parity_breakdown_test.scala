package fasttext

import java.nio.charset.StandardCharsets

import org.scalatest.funsuite.AnyFunSuite

import fasttext.FastTextModelLoader.Loaded
import fasttext.cpp_mirror.FastTextDictionary
import java.nio.file.{Files, Path, Paths}

/**
 * Parity breakdown: checks each fastText C++ behaviour in FastTextDictionary on its own, so when
 * FastTextScorerParityTest fails, this suite points at WHICH step diverged.
 *
 * background (how cpp dictionary.cpp works): "not good" → split into words: not, good, </s> → hash each one ← this is
 * the hash() step (699505802, -94359080, -677604519) → combine 2 hashes → bigram row numbers → list of row numbers ←
 * this is the ids() result
 */
class FastTextParityBreakdownTest extends AnyFunSuite {

  /* setup():
    From vocab.txt, build word2Id dictionary
   */
  final private case class Fixture(nWords: Int, bucket: Int, dictionary: FastTextDictionary)

  private def setup(): Fixture = {
    val vocabPath: Path = Paths.get("src/test/resources/fasttext/tiny_quality/vocab.txt")
    require(Files.exists(vocabPath), s"vocabPath fixtures not found: ${vocabPath.toAbsolutePath}")
    val artifactDir: String = vocabPath.getParent.toString

    val loadedDataClass: Loaded = FastTextModelLoader.load(artifactDir)

    val dictionary: FastTextDictionary = new FastTextDictionary(
      loadedDataClass.word2Id,
      loadedDataClass.config.labelPrefix, // "__label__"
      loadedDataClass.config.wordNgrams,  // 2
      loadedDataClass.config.nWords,      // grep n_words src/test/resources/fasttext/tiny_quality/manifest.json
      loadedDataClass.config.bucket       // grep bucket src/test/resources/fasttext/tiny_quality/manifest.json
    )
    Fixture(loadedDataClass.config.nWords, loadedDataClass.config.bucket, dictionary)
  }

  private val fixture: Fixture = setup()

  private def ids(text: String): List[Int] =
    fixture.dictionary.collectInputIds(text.getBytes(StandardCharsets.UTF_8)).toArray.toList

  private def hash(word: String): Int = fixture.dictionary.fnv1aHash(word.getBytes(StandardCharsets.UTF_8))

  /* Call flow
  collectInputIds("not good")                          ← ids() calls this
  ├─ step1. split on isSeparator
  │    "not good" → ["not", "good"]   (+ "</s>" appended at end)
  │
  ├─ step2-1. addToken for each word
  │    "not"  → in vocab → ids += 1   wordHashes += 699505802
  │    "good" → in vocab → ids += 2   wordHashes += -94359080
  │    "</s>" → in vocab → ids += 0   wordHashes += -677604519
  │    └─ step2-2. fnv1aHash                   ← hash() calls only this
  │         fnv1aHash("not")  = 699505802
  │         fnv1aHash("good") = -94359080
  │         fnv1aHash("</s>") = -677604519
  │
  │    now: ids        = [1, 2, 0]
  │         wordHashes = [699505802, -94359080, -677604519]
  │
  └─ step3. addWordNgrams (combine 2 neighbouring hashes → bigram row)
       (699505802, -94359080)   "not good"  → 3,777,339 + 591,462   = 4,368,801
       (-94359080, -677604519)  "good </s>" → 3,777,339 + 1,808,417 = 5,585,756

       ids = [1, 2, 0, 4368801, 5585756]               ← ids() returns this

   */
  /* =========================================================================
     1. FNV-1a hash (dictionary.cc Dictionary::hash), signed-byte semantics

     these 3 tokens are enough to cover:
        1) positive int
        2) negative int
        3) white space

    if error happen, check `cpp_mirror/FastTextDictionary.scala, fnv1aHash()`
   ========================================================================= */
  test("step 2-2 fnv1aHash: fnv1a: ASCII words match C++") {
    assert(hash("not") == 699505802)
    assert(hash("good") == -94359080)
    assert(hash("</s>") == -677604519)
  }

  test("step 2-2 fnv1aHash: fnv1a: non-ASCII bytes are sign-extended like C++ int8_t") {
    // UTF-8 bytes >= 0x80: an unsigned (& 0xFF) implementation gives a different value.
    assert(hash("日本語") == 308035559)
  }

  /* =========================================================================
     2. Bigram rows (addWordNgrams): 64-bit sign extension + unsigned modulo

     if error happen, check `cpp_mirror/FastTextDictionary.scala, addWordNgrams()`
   ========================================================================= */
  test("step3 addWordNgrams: bigram rows: 'buy cheap' -> words then bigrams, in fastText order") {
    // [buy, cheap, </s>] word rows, then bigrams (not,good) and (good,</s>)
    assert(ids("buy cheap") == List(13, 14, 0, 136, 568))
  }

  test("step3 breakpoint: bigram rows always land in [nWords, nWords + bucket)") {
    val text: String  = "not good"
    val numWords: Int = text.split(" ").length // 2
    // take last 2 items from [not, good, </s>, not good, good </s>]
    val bigramRows: List[Int] = ids(text).takeRight(numWords)

    bigramRows.foreach { row =>
      assert(row >= fixture.nWords && row < fixture.nWords + fixture.bucket, s"row $row out of bucket range")
    }
  }

  /* =========================================================================
     3. Word not in vocab: no row of its own, but its hash still feeds bigrams

     if error happen, check `cpp_mirror/FastTextDictionary.scala, addToken()`

     ex) not -> 1
     </s> -> 0
     not xyzzy -> 5169534
     xyzzy </s> -> 5023083
   ========================================================================= */
  test("step2-1. addToken: word not in vocab contributes bigrams only") {
    // 'xyzzy' is not in vocab: rows = [buy, </s>] + bigrams (buy,xyzzy), (xyzzy,</s>)
    assert(ids("buy xyzzy") == List(13, 0, 637, 1823))
  }

  /* =========================================================================
     4. Separators: exactly 7 ASCII bytes; U+3000 is NOT a separator
   ========================================================================= */
  test("step 1 isSeparator: ASCII separators (tab, repeated spaces) split the same as one space") {
    val expected = ids("not good")
    assert(ids("not\tgood") == expected)
    assert(ids("not   good") == expected)
    assert(ids(" not good ") == expected)
  }

  test("step 1 isSeparator: U+3000 ideographic space does not split: one out of vocab token") {
    // "日本語\u3000テスト" is ONE token (out of vocab) -> only </s> row + one bigram
    assert(ids("日本語\u3000テスト") == List(0, 2002))
  }

  /* =========================================================================
     5. Label-prefixed out of vocab token is dropped entirely (no row, no hash)
   ========================================================================= */
  test("step 2-1 (addToken -> startsWithLabelPrefix): __label__ token is ignored, as if it were not there") {
    assert(ids("not __label__hq good") == ids("not good"))
  }

  /* =========================================================================
     6. EOS: '</s>' is always appended, so even empty text yields ids
   ========================================================================= */
  test("step 1 collectInputIds: empty text still yields the EOS row") {
    assert(ids("") == List(0))
  }

}
