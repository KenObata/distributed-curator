package fasttext

/*
Goal is to do input normalization (= convert to one line),
 applied BEFORE fastText scoring.
Why? because fasttext can only take a line, not a paragraph.

Not a C++ mirror (fastText itself does no normalization),
so it lives outside cpp_mirror/.
It reproduces, character for character, the Python preprocessing used to build the PR-5
oracle fixtures (originally DCLM's classify_fasttext_hq_prob):

    " ".join(text.strip().splitlines())

Character sets below were enumerated from CPython 3.12 (str.isspace / str.splitlines)
over the whole BMP. All of them are BMP chars, so iterating Java UTF-16 `Char`s is exact
(surrogate halves never match).
 */
object TextNormalizer {

  /**
   * Equivalent of Python `" ".join(text.strip().splitlines())`.
   *
   * ex)
   *   - "a\nb" -> "a b"
   *   - "a\r\nb" -> "a b" (\r\n is ONE line break)
   *   - "a\n\nb" -> "a b" (empty line in the middle -> two spaces, as Python)
   *   - "a\u2028b" -> "a b" (Unicode line separator)
   *   - " a b \n" -> "a b"
   *   - "a\u3000b" -> "a\u3000b" (U+3000 is whitespace, NOT a line break: kept in the middle)
   *   - " \n " or "" -> ""
   */
  def normalize(text: String): String = {
    // str.strip(): drop leading/trailing Python whitespace
    var start: Int = 0
    var end: Int   = text.length
    while (start < end && isPyWhitespace(text.charAt(start))) start += 1
    while (end > start && isPyWhitespace(text.charAt(end - 1))) end -= 1

    // in JVM, string is immutable, so every modification
    // creates a new String obj, StringBuilder modifies without obj create.
    val stringBuilder = new java.lang.StringBuilder(end - start)
    var i: Int        = start
    while (i < end) {
      val char: Char = text.charAt(i)
      if (isPyLineBreak(char)) {
        // splitlines() + " ".join(): every line break becomes one space.
        // After strip there is no leading/trailing break (all breaks are whitespace),
        // so splitlines' "no empty last line" rule never comes into play.
        if (char == '\r' && i + 1 < end && text.charAt(i + 1) == '\n') i += 1
        stringBuilder.append(' ')
      } else {
        stringBuilder.append(char)
      }
      i += 1
    }
    stringBuilder.toString
  }

  /* This is the main function of this file.
   Arg:
    - documentUTF8Bytes: Each call gets one document. Spark decoded String col in UTF-8 bytes
      but in JVM form, -127 to 128.
   */
  def normalizeBytes(documentUTF8Bytes: Array[Byte]): Array[Byte] = {
    /* Step1. str.strip(): drop leading/trailing Python whitespace */
    var codePointBytesStartIndex: Int = 0
    var end: Int                      = documentUTF8Bytes.length

    /* Step 1-1. drop leading Python whitespace */
    var isStripDone: Boolean = false
    while (codePointBytesStartIndex < end && !isStripDone) {
      val leadByteUTF: Int    = convertToUTF8IntRange(documentUTF8Bytes(codePointBytesStartIndex))
      val sequenceLength: Int = getUTF8SequenceLengthPerChar(leadByteUTF)

      if (sequenceLength == InvalidSequenceLength) {
        isStripDone = true // invalid byte -> fallbackCodePoint, which is not whitespace
      } else {
        val codePoint: Int = utf8toCodePoint(
          documentUTF8Bytes,
          codePointBytesStartIndex,
          sequenceLength,
          end
        )
        if (isPyWhitespace(codePoint)) {
          codePointBytesStartIndex += sequenceLength
        } else { isStripDone = true }
      }
    }
    /* Step 1-2. drop trailing Python whitespace
        e.g. while (end > codePointBytesStartIndex && isPyWhitespace(documentUTF8Bytes(end - 1))) end -= 1
     */
    isStripDone = false
    while (end > codePointBytesStartIndex && !isStripDone) {
      // we don't know the last character's lead index from end index,
      // so walk back over continuation bytes to find the last character's lead byte
      var leadByteIndex: Int = end - 1
      while (
        leadByteIndex > codePointBytesStartIndex &&
        isContinuationByte(convertToUTF8IntRange(documentUTF8Bytes(leadByteIndex)))
      ) leadByteIndex -= 1
      val leadByteUTF: Int    = convertToUTF8IntRange(documentUTF8Bytes(leadByteIndex))
      val sequenceLength: Int = getUTF8SequenceLengthPerChar(leadByteUTF)

      if (sequenceLength == InvalidSequenceLength) {
        isStripDone = true // invalid byte -> fallbackCodePoint, which is not whitespace
      } else {
        val codePoint: Int = utf8toCodePoint(
          documentUTF8Bytes,
          end - sequenceLength,
          sequenceLength,
          end
        )
        if (isPyWhitespace(codePoint)) {
          end = leadByteIndex
        } else { isStripDone = true }
      }
    }

    /* Step2. do splitlines() + " ".join(): every line break becomes one space.
      After strip there is no leading/trailing break (all breaks are whitespace),
      so splitlines' "no empty last line" rule never comes into play.
     */
    val finalOutput: Array[Byte] = new Array[Byte](end - codePointBytesStartIndex)

    var i: Int                = codePointBytesStartIndex
    var outputWriteIndex: Int = 0
    while (i < end) {
      // Step2-1. get codePoint from document bytes's start index i.
      val leadByteUTF: Int    = convertToUTF8IntRange(documentUTF8Bytes(i))
      val sequenceLength: Int = getUTF8SequenceLengthPerChar(leadByteUTF)
      if (sequenceLength == InvalidSequenceLength) {
        finalOutput(outputWriteIndex) = documentUTF8Bytes(i) // copy the bad byte unchanged
        outputWriteIndex += 1
        i += 1
      } else {
        val codePoint: Int = utf8toCodePoint(documentUTF8Bytes, i, sequenceLength, end)
        if (isPyLineBreak(codePoint)) {
          // Step2-2. Replace a line break by one space
          if (codePoint == '\r' && i + 1 < end) {
            val leadByteUTFNext: Int    = convertToUTF8IntRange(documentUTF8Bytes(i + 1))
            val sequenceLengthNext: Int = getUTF8SequenceLengthPerChar(leadByteUTFNext)
            if (sequenceLengthNext != InvalidSequenceLength) {
              val codePointNext: Int = utf8toCodePoint(documentUTF8Bytes, i + 1, sequenceLengthNext, end)
              if (codePointNext == '\n') i += 1
            }
          }
          finalOutput(outputWriteIndex) = ' '
          outputWriteIndex += 1
        } else {
          // Step2-3. copy non line break bytes to ourput.
          // reminder that a char consists from more than 1 sequenceLength
          for (offsetPos <- 0 until sequenceLength) {
            finalOutput(outputWriteIndex) = documentUTF8Bytes(i + offsetPos)
            outputWriteIndex += 1
          }
        }
        i += sequenceLength // iterate char by char
      }
    }
    // drop Null trailing bytes in Array.
    java.util.Arrays.copyOf(finalOutput, outputWriteIndex)
  }

  /* normalizeBytes()'s documentUTF8Bytes is Array[Byte] and one char can be more than one byte.
     so we need to know from-to in sequence length to know what char are we dealing with.
     UTF follows a rule that if we look at top bits, we know how many bytes are there for a char.
     Args:
     - leadByteUTF: bytes in UTF8, meaning it's unsigned, range from 0 - 255.
   */
  private def getUTF8SequenceLengthPerChar(leadByteUTF: Int): Int =
    if (leadByteUTF < 0x80) 1       // 0xxxxxxx
    else if (leadByteUTF < 0xc0) -1 // 10xxxxxx: continuation byte, can't start a character
    else if (leadByteUTF < 0xe0) 2  // 110xxxxx
    else if (leadByteUTF < 0xf0) 3  // 1110xxxx
    else if (leadByteUTF < 0xf8) 4  // 11110xxx
    else -1                         // 11111xxx: not used by UTF-8

  private val ByteSize2LeadByteMask: Array[Int] = Array(
    /* Goal is to get mask based on how many bytes that a char in unicode has
    ex)
    char = U+3000
    bytes = E3 80 80
    bit=  11100011 10000000 10000000
    mask  0000_1111
    leadByte result = 0000_0011
     */
    0x00, // unused
    0x7f, // 0111_1111  1 byte : 0xxxxxxx
    0x1f, // 0001_1111  2 bytes: 110xxxxx
    0x0f, // 0000_1111  3 bytes: 1110xxxx
    0x07  // 0000_0111  4 bytes: 11110xxx
  )

  private val MaxUtf8SequenceLength: Int      = 4
  private val fallbackCodePoint: Int          = 0xfffd // "?" when we can't decode UTF8
  private val InvalidSequenceLength: Int      = -1     // If the sequence length is −1, stop and use fallbackCodePoint
  private val ContinuationByteUsableBits: Int = 6      // we only read last 6 bits from ContinuationByte

  // jvmByte has - 127 to 128 range, UTF8 requires 0 - 257
  private[fasttext] def convertToUTF8IntRange(jvmByte: Byte): Int = java.lang.Byte.toUnsignedInt(jvmByte)

  /**
   * Goal: convert UTF8 to unicode code point.
   *   - unicode defines maping of char -> id such as "a" -> 97.
   *   - UTF8 define maping of unicode ID such as 0x3000 (=12288) -> E3 80 80.
   *
   * Motivation: this function is used to check if a char is isPyWhitespace in the byte world.
   *
   * This function is called one char at a time. But bytes contain entire document. Args:
   *   - bytes: one document
   *   - position: this fn walks through the document one character at a time, and a character can be 1–4 bytes:
   *     - sequenceLength: Returns
   *   - Int: unicode code point
   *
   * ex) why position? bytes: 61 E3 80 80 62 ("a", U+3000, "b") position: 0 1 4 length: 1 3 1 → next position = position
   * + sequenceLength
   *
   * returns: 0x61 (=97), 0x3000, 0x62
   */
  private[fasttext] def utf8toCodePoint(
    documentUTF8Bytes: Array[Byte],
    codePointBytesStartIndex: Int,
    sequenceLength: Int,
    end: Int
  ): Int = {
    require(
      sequenceLength >= 1 && sequenceLength <= MaxUtf8SequenceLength,
      s"sequenceLength must be 1..4 by UTF8 design, got $sequenceLength"
    )

    if (codePointBytesStartIndex + sequenceLength > end) return fallbackCodePoint // truncated at the end

    val leadByte: Int =
      convertToUTF8IntRange(documentUTF8Bytes(codePointBytesStartIndex)) // UTF-8 requires 0 - 255 range.
    val leadByteMask: Int          = ByteSize2LeadByteMask(sequenceLength)
    val intermediateCodePoint: Int = leadByte & leadByteMask

    accumulateContinuationBytes(documentUTF8Bytes, codePointBytesStartIndex, sequenceLength, intermediateCodePoint)
  }

  /**
   * This is a helper for UTF8toCodePoint. When input UTF8 has more than one byte such as U+3000's E3 80 80, this
   * function adds continuationByte to intermediateCodePoint
   */
  private def accumulateContinuationBytes(
    documentUTF8Bytes: Array[Byte],
    codePointBytesStartIndex: Int,
    sequenceLength: Int,
    intermediateCodePoint: Int
  ): Int = {
    val lastSixBitsMask    = 0x3f // 0011_1111: we only use low 6 bits of continuation byte
    var tempCodePoint: Int = intermediateCodePoint

    var byteIndexInChar: Int = 1 // 0 is intermediateCodePoint
    while (byteIndexInChar < sequenceLength) {
      val continuationByte: Int = convertToUTF8IntRange(documentUTF8Bytes(codePointBytesStartIndex + byteIndexInChar))
      if (!isContinuationByte(continuationByte)) return fallbackCodePoint

      tempCodePoint =
        tempCodePoint << ContinuationByteUsableBits // initialize for next codePoint. read only last 6 bits.
      tempCodePoint = tempCodePoint | (continuationByte & lastSixBitsMask) // add continuationByte

      byteIndexInChar += 1
    }
    tempCodePoint
  }

  /** True if the byte has the UTF-8 continuation prefix 10xxxxxx. Expects an unsigned byte (0..255). */
  private def isContinuationByte(unsignedByte: Int): Boolean = {
    val topTwoBitsMask: Int             = 0xc0 // 1100_0000
    val expectedContinuationPrefix: Int = 0x80 // 1000_0000
    (unsignedByte & topTwoBitsMask) == expectedContinuationPrefix
  }

  /**
   * Python str.isspace() — 29 BMP code points (CPython 3.12). Notes:
   *   - backslash u: represents unicode ID, code point, in hex.
   */
  private[fasttext] def isPyWhitespace(codePoint: Int): Boolean =
    (codePoint >= '\u0009' && codePoint <= '\u000d') ||   // \t \n \v \f \r
      (codePoint >= '\u001c' && codePoint <= '\u001f') || // file/group/record/unit separators
      codePoint == ' ' || codePoint == '\u0085' || codePoint == '\u00a0' || codePoint == '\u1680' ||
      (codePoint >= '\u2000' && codePoint <= '\u200a') ||
      codePoint == '\u2028' || codePoint == '\u2029' || codePoint == '\u202f' || codePoint == '\u205f' || codePoint == '\u3000'

  /* Python str.splitlines() boundaries
   *  10 code points (\r\n handled as one in normalize).
   */
  private[fasttext] def isPyLineBreak(codePoint: Int): Boolean = codePoint == '\n' ||
    codePoint == '\u000b' || codePoint == '\u000c' || codePoint == '\r' ||
    codePoint == '\u001c' || codePoint == '\u001d' || codePoint == '\u001e' ||
    codePoint == '\u0085' || codePoint == '\u2028' || codePoint == '\u2029'

}
