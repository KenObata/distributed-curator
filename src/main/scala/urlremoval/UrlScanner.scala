package urlremoval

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

  /** Returns `text` with every URL removed, or `text` itself (no copy) when there is none. */
  def removeUrls(text: String, tldTrie: TldTrie): String =
    // TODO:
    // var copyFrom = 0
    // findNextMatch(text, copyFrom, tldTrie) in a loop:
    //   Some(urlMatch) => append text[copyFrom, urlMatch.start) to a StringBuilder; copyFrom = urlMatch.end
    //   None           => append text[copyFrom, end); return
    // Like regexp_replace, the search resumes at the end of the previous match.
    ???

  /** The leftmost match starting at or after `searchFrom`, as the regex would find it. */
  private[urlremoval] def findNextMatch(text: String, searchFrom: Int, tldTrie: TldTrie): Option[UrlMatch] =
    // TODO:
    // 1. First valid dot: the first '.' at dotIndex >= searchFrom + 1 where text(dotIndex - 1) is a
    //    domain char and tldTrie.longestMatchEnd(text, dotIndex + 1) != TldTrie.NoMatch.
    //    None found => None. (The earliest valid dot gives the leftmost match start.)
    // 2. domainStart = max(start of the run of domain chars ending at dotIndex - 1,
    //                      dotIndex - MaxDomainChars, searchFrom).
    // 3. matchStart: only if domainStart is the run's start, step left over one scheme from Schemes;
    //    then over up to MaxLeadingWhitespace isPythonWhitespace chars. Never go below searchFrom.
    // 4. Greedy domain: the LAST '.' at dotIndex2 in [domainStart + 1, domainStart + MaxDomainChars],
    //    with only domain chars between domainStart and dotIndex2, whose TLD (+ \b) matches.
    //    Step 1's dot qualifies, so one always exists.
    // 5. matchEnd: tldEnd of that dot, then extend over isPathChar chars.
    ???

  /** DCLM's domain class `[-a-zA-Z0-9@:%._\+~#=]` (ASCII only). */

  /** DCLM's path class `[-a-zA-Z0-9()@:%_\+.~#?&//=]` (ASCII only). */

  /**
   * Python's `\s` for str: tab, LF, VT, FF, CR, 0x1C-0x20, U+0085, U+00A0, U+1680, U+2000-U+200A, U+2028, U+2029,
   * U+202F, U+205F, U+3000. All in the BMP (Basic Multilingual Plane), so one Char each. Same set as the explicit class
   * in url_removal.py.
   */
  private[urlremoval] def isPythonWhitespace(textChar: Char): Boolean = ???

  /**
   * Python's `\b` right after a TLD. The TLD ends in a word char, so the boundary holds when `index` is the end of the
   * text or the code point at `index` is not `[\p{L}\p{N}_]`. Use Character.codePointAt, not text(index): an emoji or
   * other non-BMP char is two Chars.
   */
  private[urlremoval] def isPythonWordBoundaryAfter(text: String, index: Int): Boolean = ???
}
