package urlremoval

import scala.collection.mutable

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
   * This function is for reading lookup from input text. Finds the longest TLD that starts at `tldStart` and is
   * followed by Python's word boundary (`\b`).
   *
   * This is what the regex's trie alternation does: its Option groups are greedy, so it tries the longest TLD first and
   * falls back to a shorter one when `\b` fails.
   *
   * @param doc
   *   the document text
   * @param tldStartIndexInDoc
   *   index of the first TLD character (the one after the '.')
   * @return
   *   the end index in doc that has matched TLD, or [[TldTrie.NoMatch]] ex) doc = "Hello example.com\b", TLD = [com,
   *   ai, etc...], docPointer = 14 return 17
   */
  def lookupLongestTldEndDocIndex(doc: String, tldStartIndexInDoc: Int): Int = {
    var nodePointer       = root
    var docPointer: Int   = tldStartIndexInDoc
    var bestEndIndex: Int = TldTrie.NoMatch
    var isDone: Boolean   = false
    while (docPointer < doc.length && !isDone) { // we can't use isPythonWordBoundaryAfter here. TLD contains '-' which is boundary
      val char: Char = doc(docPointer)
      if (char < TldTrie.AsciiAlphabetSize) {
        if (nodePointer.asciiChildren(char) != null) {
          // go to child
          nodePointer = nodePointer.asciiChildren(char)
          docPointer += 1
          // process child data
          if (nodePointer.isTldEnd && UrlScanner.isPythonWordBoundaryAfter(doc, docPointer)) {
            bestEndIndex = docPointer
          }
        } else {
          isDone = true // when true, no need to move bestEndIndex
        }
      } else {
        val nonAsciiElement: Option[TldTrie.TrieNode] = nodePointer.nonAsciiChildren.get(char)
        if (nonAsciiElement != None) {
          // go to child
          nodePointer = nonAsciiElement.get
          docPointer += 1
          // process child data
          if (nodePointer.isTldEnd && UrlScanner.isPythonWordBoundaryAfter(doc, docPointer)) {
            bestEndIndex = docPointer
          }
        } else {
          isDone = true
        }
      }

    } // End of While
    bestEndIndex
  }

}

object TldTrie {

  /** Returned by [[TldTrie.lookupLongestTldEndDocIndex]] when no TLD followed by `\b` starts at the position. */
  val NoMatch: Int = -1

  // TrieNode has asciiChildren and nonAsciiChild. AsciiAlphabetSize decides the boundary.
  final private val AsciiAlphabetSize = 128

  /**
   * One trie node. At object level, so it captures no outer instance. Why Array for Ascii vs HashMap for non Ascii.
   *   - As rule of thumb, Array is more efficient in both latency and memory because hashmap includes boxing for key.
   *   - Ascii is only 128 chars, so allocating Array is small memory.
   *   - nonAscii has 65,535 (=2^16 bit - 1) we can't allocate this much memory for each char in doc.
   */
  final private[urlremoval] class TrieNode {
    val asciiChildren: Array[TrieNode]                    = new Array[TrieNode](AsciiAlphabetSize)
    val nonAsciiChildren: mutable.HashMap[Char, TrieNode] = new mutable.HashMap[Char, TrieNode]
    var isTldEnd: Boolean                                 = false
  }

  /**
   * Builds the trie from the TLD literals passed in from Python. reminder - Trie is per task, not per row. Caller
   * instantiates in a class.
   */
  def buildTrie(tldLiterals: Seq[String]): TldTrie = {
    val root: TrieNode    = new TrieNode
    var pointer: TrieNode = root
    for (tld <- tldLiterals) {
      pointer = root
      for (char <- tld)
        if (char < AsciiAlphabetSize) {
          if (pointer.asciiChildren(char) == null) {
            pointer.asciiChildren(char) = new TrieNode
          }
          pointer = pointer.asciiChildren(char)
        } else {
          // in hashmap, access without char exist throws NoSuchElementException, use get
          val nonAsciiElement: Option[TrieNode] = pointer.nonAsciiChildren.get(char)
          if (nonAsciiElement == None) {
            pointer.nonAsciiChildren(char) = new TrieNode
          }
          pointer = pointer.nonAsciiChildren(char)
        }
      pointer.isTldEnd = true
    }
    new TldTrie(root)
  }

}
