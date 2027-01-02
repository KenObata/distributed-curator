package urlremoval

import com.utils.Utils.isPyWhitespace

import java.lang.StringBuilder // this wraps a java.lang.StringBuilder for being appendable
/**
 * One URL to remove: the characters from `start` (inclusive) to `end` (exclusive). At top level, so it captures no
 * outer instance.
 */
final case class UrlMatch(start: Int, end: Int)

/**
 * Removes URLs exactly as DCLM's URL regex does, without running a regex:
 * `\s{0,10}(?:((https?|ftp)://))?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.(TLDs)\b([-a-zA-Z0-9()@:%_\+.~#?&//=]*)`
 *
 * The regex tries a match from every start position. This scan jumps to each '.' instead, and works out the match the
 * regex would have made. Only called on rows where the gate is open (Spark `rlike`). The IPv4 (dotted-quad address)
 * step is not done here.
 */
object UrlScanner {

  /** If URL matched, also remove whitespaces in front of each URL up to 10. ref: this is mirroring DCLM's `\s{0,10}` */
  final private val MaxLeadingWhitespace = 10

  /** DCLM's `{1,256}`: the most domain characters before the TLD's '.'. */
  final private val MaxDomainChars = 256

  /** DCLM's `(https?|ftp)://`. At one position at most one of them can match. */
  final private val Schemes: Array[String] = Array("https://", "http://", "ftp://")

  /** MAIN entry file called from UDF ex usage) updatedText: String = UrlScanner.removeUrls(doc, tldTrie) */
  def removeUrls(doc: String, tldTrie: TldTrie): String = {

    /**
     * Args:
     *   - doc
     * Returns `doc` with every URL removed, or `doc` itself (no copy) when there is none.
     */
    var copyFrom                   = 0
    val finalOutput: StringBuilder = new StringBuilder()
    var isDone: Boolean            = false
    while (copyFrom < doc.length && !isDone) {
      val resultMatch: Option[UrlMatch] = findNextMatch(doc, copyFrom, tldTrie)
      if (resultMatch != None) {
        finalOutput.append(doc, copyFrom, resultMatch.get.start) // before URL section
        copyFrom = resultMatch.get.end
      } else {
        if (copyFrom > 0) {
          // after URL section. copyFrom is the resultMatch.get.end in the previous loop
          finalOutput.append(doc, copyFrom, doc.length) // StringBuilder endIndex is exclusive.
        }
        isDone = true
      }
    }

    // return
    if (copyFrom > 0) {
      finalOutput.toString
    } else {
      doc
    }
  }

  private[urlremoval] def findNextMatch(doc: String, searchFrom: Int, tldTrie: TldTrie): Option[UrlMatch] = {
    /*

    1.does TLD match?
    2.Find start index of valid URL.
    3.(optional) If domain (2) is hit, include startIndex until scheme, e.g http.
    4.(optional) If domain (2) is hit, also remvoe white space before URL (up to 10).
    5.(optional) takes care second dot: If domain (2) is hit, from dot, walk right until last valid domain char,
      At each dot on the way, run lookupLongestTldEndDocIndex. If it finds a TLD, that TLD's end replaces endIndex
      Note: why valid domain, not valid path? it's because DCLM uses domain regardless of which one is better.
    6.(optional) If domain (2) is hit, update endIndex of valid URL beyond step5 using validPath.
     */
    var startIndex: Int    = searchFrom
    var i: Int             = searchFrom
    var domainPointer: Int = searchFrom
    var isDone: Boolean    = false

    var endIndex: Int = TldTrie.NoMatch
    while (i < doc.length && !isDone && i != -1) {
      i = doc.indexOf('.', i + 1) // search starts from i + 1
      if (i != -1) {
        // 1.does TLD match?
        endIndex = tldTrie.lookupLongestTldEndDocIndex(doc, i + 1)
        if (endIndex != TldTrie.NoMatch) {
          // 2. Find start index of valid URL domain.
          domainPointer = i - 1
          while (
            domainPointer >= searchFrom && i - domainPointer <= MaxDomainChars
            && isValidDomainChar(doc(domainPointer))
          ) domainPointer -= 1
          if (domainPointer + 1 != i) { // then a valid domain is found in front of dot.
            startIndex = domainPointer + 1

            // 3.(optional) Include startIndex until scheme, http.
            startIndex = findURLSchemeStartIndex(doc, startIndex, searchFrom)

            // 4.(optional) also remvoe white space before URL (up to 10).
            var counter = 0
            while (
              counter < MaxLeadingWhitespace && startIndex - 1 >= searchFrom && isPyWhitespace(doc(startIndex - 1))
            ) {
              startIndex -= 1
              counter += 1
            }

            /*5.(optional) takes care second or more dots */
            var secondDotTrackPointer: Int = endIndex

            while (
              secondDotTrackPointer < doc.length && secondDotTrackPointer - (domainPointer + 1) <= MaxDomainChars && isValidDomainChar(
                doc(secondDotTrackPointer)
              )
            ) {
              // Note: we can't use doc.indexOf('.', endIndex)
              // because we need to check every character between the two dots is a domain character
              if (doc(secondDotTrackPointer) == '.') {
                val secondDotIndexInDoc: Int = tldTrie.lookupLongestTldEndDocIndex(doc, secondDotTrackPointer + 1)
                if (secondDotIndexInDoc != TldTrie.NoMatch) {
                  endIndex = secondDotIndexInDoc
                }
              }
              secondDotTrackPointer += 1
            }
            /* 6.(optional) Find endIndex of valid URL beyond TLD.
                ex) doc = "example.com/page=1"
                TLD stops at com but we need endIndex at the end of doc
                Note: this incldues second dot "." */
            while (endIndex < doc.length && isValidURLPathChar(doc(endIndex))) endIndex += 1

            isDone = true
          }

        }
      }

    } // End of While
    if (endIndex != TldTrie.NoMatch && isDone) {
      Some(UrlMatch(startIndex, endIndex))
    } else {
      None
    }

  }

  /** DCLM's path class `[-a-zA-Z0-9()@:%_\+.~#?&//=]` (ASCII only). */
  private[urlremoval] def isValidURLPathChar(char: Char): Boolean = {
    /* This function is called every char after to the dot "."
    Definition of path:
    - isValidDomainChar
    - additional symbols = ( ) ? & /
    ex) www.example.com
    First dot does not match TLD, so only the second dot calls this function.
    e -> true, l -> true, p -> true, ...
     */
    val isValid: Boolean = isValidDomainChar(char) ||
      char == '(' ||
      char == ')' ||
      char == '?' ||
      char == '&' ||
      char == '/'
    isValid
  }

  private[urlremoval] def findURLSchemeStartIndex(doc: String, startIndexOfDomain: Int, searchFrom: Int): Int = {
    /*
      URLScheme: https://, ftp::
      Mirroring DCLM which removes URL inclusinf http
    Args:
      - doc
      - startIndexOfDomain: ex) https://example.com => `e`
      - searchFrom: find should not go left than searchFrom
    Return:
      - startIndexOfURLScheme: ex) https://example.com => `h`
     */
    var startIndexOfURLScheme: Int = startIndexOfDomain

    for (scheme <- Schemes) {
      val candidateStartIndexOfURLScheme = startIndexOfDomain - scheme.length()
      if (doc.startsWith(scheme, candidateStartIndexOfURLScheme) && candidateStartIndexOfURLScheme >= searchFrom) {
        startIndexOfURLScheme = candidateStartIndexOfURLScheme
      }
    }
    startIndexOfURLScheme
  }

  private[urlremoval] def isValidDomainChar(char: Char): Boolean = {
    /* This function is called every char left to the dot "."
    Definition of domain:
    - it is only ASCII english letters Cap/no Cap
    - it is number
    - '-' or @ or : or % or "." or _ or + or ~ or # or =
    ex) www.example.com
    First dot does not match TLD, so only the second dot calls this function.
    e -> true, l -> true, p -> true, ...
     */
    val isEnglish: Boolean = (char >= 'a' && char <= 'z') ||
      (char >= 'A' && char <= 'Z')
    val isNumber: Boolean = char >= '0' && char <= '9'
    val isSymbol: Boolean = char == '-' || char == '@' || char == ':' || char == '%' ||
      char == '.' || char == '_' || char == '+' || char == '~' || char == '#' || char == '='
    isNumber || isEnglish || isSymbol
  }

  /**
   * Goal: Python's `\b` at `index` (right after a candidate TLD).
   * Why check before vs after for boundary, not just after TLD is non isPythonWordChar?
   * =>  a boundary exists when exactly one of the chars before
   * and after `index` is a Python word char `[\p{L}\p{N}_]`.
   * This is mirroring DCLM's definition, does not mean one approach is better than the other.
   *
   * Use Character.codePointAt, not doc(index): an emoji or
   * other non-BMP char is two Chars.
   */
  private[urlremoval] def isPythonWordBoundaryAfter(doc: String, index: Int): Boolean = {
    val isWordBefore: Boolean = index > 0 && isPythonWordChar(doc.codePointBefore(index))
    val isWordAfter: Boolean  = index < doc.length && isPythonWordChar(doc.codePointAt(index))
    isWordBefore != isWordAfter
  }

  private[urlremoval] def isPythonWordChar(codePoint: Int): Boolean = {

    /**
     * Python's `\w` for str: a letter (L*), a number (Nd, Nl, No), or `_`. Usecase: This will be used in
     * isPythonWordBoundaryAfter which eventually used in TldTrie.scala to lookup Trie match
     */
    val charType: Int = Character.getType(codePoint)
    val isNumber: Boolean = charType == Character.DECIMAL_DIGIT_NUMBER ||
      charType == Character.LETTER_NUMBER ||
      charType == Character.OTHER_NUMBER
    val isChar: Boolean = codePoint == '_' || Character.isLetter(codePoint)

    isChar || isNumber
  }

}
