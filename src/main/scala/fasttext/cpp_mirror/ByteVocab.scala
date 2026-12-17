package fasttext.cpp_mirror

final class ByteVocabMap private (vocabDotText: Array[Array[Byte]], configNwords: Int) {

  require(vocabDotText.nonEmpty, "vocab.txt is empty; a fastText vocabulary always contains at least </s>")

  /*
  - hashTableSize: the size of array in the largest power of two ≤ 2n
    - why almost double of configNwords? this is to avoid hash colision.

  - hashTableWordsAsKeys: [ex1Byte, ex2Byte, ...]
  - hashTableHashFnForLookUp: [1234, 5678, ...]
  - hashTableLineNumberAsValues: [line 1, line 2, ...]
  - maskToFitTableSize: we need an index to be less than configNwords
    so that Array lookup avoid out of bounds error.
    - all higher positions are 0, so use & operation to set higher positions 0.
   */
  private val hashTableSize: Int          = Integer.highestOneBit(configNwords * 2) << 1
  private val maskToFitTableSize: Int     = hashTableSize - 1
  private val hashTableWordsAsKeys        = new Array[Array[Byte]](hashTableSize)
  private val hashTableHashFnForLookUp    = new Array[Int](hashTableSize)
  private val hashTableLineNumberAsValues = Array.fill(hashTableSize)(-1)

  init() // runs during construction, after the arrays above exist

  private def dupVocabValidation(word: Array[Byte], wordHash: Int, i: Int): Unit =
    /* Why we can't run this function in FastTextModelLoader.scala?
       because to run dup check, it requires a data structure like hashMap.
       FastTextModelLoader.scala does not create such hashMap for memory efficiency.
       Hence, we run dup check here.
     */
    require(getLineNumber(word, 0, word.length, wordHash) < 0, s"duplicate vocab entry at line $i")

  private def init(): Unit = {
    /* Goal is to generate:
    - hashTableWordsAsKeys
    - hashTableHashFnForLookUp
    - hashTableLineNumberAsValues

    use mix() to spread high bits into lower bits to avoid hash collision.
    mirror java hashMap mechanism.
     */
    var i = 0
    while (i < configNwords) {
      val word: Array[Byte] = vocabDotText(i)
      val wordHash: Int     = FastTextDictionary.fnv1aHash(word, 0, word.length)
      dupVocabValidation(word, wordHash, i)

      var index: Int = ByteVocabMap.mix(wordHash) & maskToFitTableSize
      // Find an non occupied index by probing next index.
      while (hashTableWordsAsKeys(index) != null) index = (index + 1) & maskToFitTableSize

      hashTableWordsAsKeys(index) = word
      hashTableHashFnForLookUp(index) = wordHash
      hashTableLineNumberAsValues(index) = i
      i += 1
    }
  }

  def getLineNumber(
    oneDocumentInBytes: Array[Byte],
    currentTokenStartIndex: Int,
    currentTokenEndIndex: Int,
    wordHash: Int
  ): Int = {
    /* Goal is to look up line number from {"token in Arary[bytes]": "line 123 in vocab.txt"}
      This function is called for every token.
    [IMPORTANT]
    There are mapping, wordHash;
    - mapping of {"token in Arary[bytes]": "line 123 in vocab.txt"}, created by init()
    - wordHash: an index in array[Bytes] for O(1) lookup.
      - why hash function? we don't use built-in hashmap, so we need to create our own hash for O(1) lookup.
      - Why not built-in hashmap? to look up, we need to create and allocate a key in Array[Byte].
      - that is why we loop up from start-end index. we avoid variable instantiation.
     */
    var index = ByteVocabMap.mix(wordHash) & maskToFitTableSize
    while (hashTableWordsAsKeys(index) != null) {
      val storedWordBytes: Array[Byte] = hashTableWordsAsKeys(index)

      val storedWordBytesStart: Int = 0
      val storedWordBytesEnd: Int   = storedWordBytes.length
      if (
        hashTableHashFnForLookUp(index) == wordHash && java.util.Arrays.equals(
          // compare storedWord vs currentToken
          storedWordBytes,
          storedWordBytesStart,
          storedWordBytesEnd,
          oneDocumentInBytes,
          currentTokenStartIndex,
          currentTokenEndIndex
        )
      ) return hashTableLineNumberAsValues(index)
      index = (index + 1) & maskToFitTableSize
    }
    -1
  }

}

object ByteVocabMap {
  @inline private def mix(wordHash: Int): Int = wordHash ^ (wordHash >>> 16)

  /*
  // don't do this; it creates second memory in FastTextDictionary.scala
  // we want only one memory word2Id in FastTextModelLoader.scala
  // and let FastTextDictionary.scala consume it.
  def from(word2Id: ObjectIntHashMap[ByteKey]): ByteVocabMap = {
    val n     = word2Id.size
    val words = new Array[Array[Byte]](n)
    val hashTableLineNumberAsValues   = new Array[Int](n)
    var i     = 0
    word2Id.forEachKeyValue { (key: ByteKey, id: Int) =>
      words(i) = key.bytes   // adjust to ByteKey's actual field name
      hashTableLineNumberAsValues(i) = id
      i += 1
    }
    new ByteVocabMap(words, hashTableLineNumberAsValues)
  }*/

  /**
   * words(i) = vocab.txt line i
   *   - configNwords: derived from manifest.json's nWord (= size of vocab.txt)
   * *
   */
  def createMap(vocabDotText: Array[Array[Byte]], configNwords: Int): ByteVocabMap =
    new ByteVocabMap(vocabDotText, configNwords)

}
