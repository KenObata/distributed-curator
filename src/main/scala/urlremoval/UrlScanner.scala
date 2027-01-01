package urlremoval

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

  /** DCLM's `\s{0,10}`: the most whitespace characters removed in front of each URL. */
  final private val MaxLeadingWhitespace = 10

  /** DCLM's `{1,256}`: the most domain characters before the TLD's '.'. */
  final private val MaxDomainChars = 256

  /** DCLM's `(https?|ftp)://`. At one position at most one of them can match. */
  Array("https://", "http://", "ftp://")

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

  /** The leftmost match starting at or after `searchFrom`, as the regex would find it. */
  private[urlremoval] def findNextMatch(doc: String, searchFrom: Int, tldTrie: TldTrie): Option[UrlMatch] = {
    // TODO:
    // 1. First valid dot: the first '.' at dotIndex >= searchFrom + 1 where doc(dotIndex - 1) is a
    //    domain char and tldTrie.lookupLongestTldEndDocIndex(doc, dotIndex + 1) != TldTrie.NoMatch.
    //    None found => None. (The earliest valid dot gives the leftmost match start.)
    // 2. domainStart = max(start of the run of domain chars ending at dotIndex - 1,
    //                      dotIndex - MaxDomainChars, searchFrom).
    // 3. matchStart: only if domainStart is the run's start, step left over one scheme from Schemes;
    //    then over up to MaxLeadingWhitespace isPythonWhitespace chars. Never go below searchFrom.
    // 4. Greedy domain: the LAST '.' at dotIndex2 in [domainStart + 1, domainStart + MaxDomainChars],
    //    with only domain chars between domainStart and dotIndex2, whose TLD (+ \b) matches.
    //    Step 1's dot qualifies, so one always exists.
    // 5. matchEnd: tldEnd of that dot, then extend over isPathChar chars.
    var i: Int          = searchFrom
    var idDone: Boolean = false
    var endIndex: Int   = TldTrie.NoMatch
    while (i < doc.length && !idDone) {
      if (doc(i) == '.') {
        endIndex = tldTrie.lookupLongestTldEndDocIndex(doc, i + 1)
        if (endIndex != TldTrie.NoMatch) {
          idDone = true
        }
      }
      i += 1
    }
    if (endIndex != TldTrie.NoMatch) {
      Some(UrlMatch(searchFrom, endIndex))
    } else {
      None
    }

  }

  /** DCLM's path class `[-a-zA-Z0-9()@:%_\+.~#?&//=]` (ASCII only). */

  private[urlremoval] def isDomainChar(char: Char): Boolean = {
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
   * Python's `\b` right after a TLD. The TLD ends in a word char, so the boundary holds when `index` is the end of the
   * doc or the code point at `index` is not `[\p{L}\p{N}_]`. Use Character.codePointAt, not doc(index): an emoji or
   * other non-BMP char is two Chars.
   */
  private[urlremoval] def isPythonWordBoundaryAfter(doc: String, index: Int): Boolean = {
    if (index == doc.length) {
      return true
    }
    val codePoint: Int = doc.codePointAt(index)
    val charType: Int  = Character.getType(codePoint)
    val isNumber: Boolean = charType == Character.DECIMAL_DIGIT_NUMBER ||
      charType == Character.LETTER_NUMBER ||
      charType == Character.OTHER_NUMBER
    val isChar: Boolean = codePoint == '_' || Character.isLetter(codePoint)
    !isChar && !isNumber
  }

}
