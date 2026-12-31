package urlremoval

/**
 * Trie of TLD (top-level domain) literals, checked by [[UrlScanner]] after each '.'.
 *
 * Build it from the same literals as Python's `_build_tld_alternation()`: `re.escape(tld)` for each IANA (Internet
 * Assigned Numbers Authority) TLD. DCLM escapes twice, so an escaped literal such as `xn\-\-p1ai` matches its
 * backslashes literally. Keep the backslashes; don't unescape.
 *
 * Matching is case-sensitive, like DCLM's URL regex.
 */
final class TldTrie private (root: TldTrie.TrieNode) {

  /**
   * Finds the longest TLD that starts at `tldStart` and is followed by Python's word boundary (`\b`).
   *
   * This is what the regex's trie alternation does: its optional groups are greedy, so it tries the longest TLD first
   * and falls back to a shorter one when `\b` fails.
   *
   * @param text
   *   the document text
   * @param tldStart
   *   index of the first TLD character (the one after the '.')
   * @return
   *   the index just past the TLD, or [[TldTrie.NoMatch]]
   */
  def longestMatchEnd(text: String, tldStart: Int): Int =
    // TODO:
    // 1. Walk from `root` along text(tldStart), text(tldStart + 1), ... while a child exists
    //    (a char >= AsciiAlphabetSize has no child) and the text hasn't ended.
    // 2. At each node with isTldEnd, if UrlScanner.isPythonWordBoundaryAfter(text, endIndex),
    //    keep endIndex as the best so far (a longer one replaces it).
    // 3. Return the best endIndex, or NoMatch.
    ???

}

object TldTrie {

  /** Returned by [[TldTrie.longestMatchEnd]] when no TLD followed by `\b` starts at the position. */
  val NoMatch: Int = -1

  /**
   * TLD literals are ASCII, so each node indexes its children by char code, which avoids boxing a Char in a HashMap on
   * the hot path.
   */
  final private val AsciiAlphabetSize = 128

  /** One trie node. At object level, so it captures no outer instance. */
  final private[urlremoval] class TrieNode {
    val children: Array[TrieNode] = new Array[TrieNode](AsciiAlphabetSize)
    var isTldEnd: Boolean         = false
  }

  /** Builds the trie from the TLD literals passed in from Python. */
  def fromTlds(tldLiterals: Seq[String]): TldTrie =
    // TODO: for each literal, walk from a new root, creating a child for each char where missing,
    //       then set isTldEnd = true on the last node. Return new TldTrie(root).
    ???

}
