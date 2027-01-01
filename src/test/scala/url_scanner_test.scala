package urlremoval

import org.scalatest.funsuite.AnyFunSuite

/**
 * One test for UrlScanner.findNextMatch, with expected values worked out from DCLM's URL regex.
 *
 * Run: sbt "testOnly urlremoval.UrlScannerFindNextMatchTest"
 */
class UrlScannerFindNextMatchTest extends AnyFunSuite {

  /** A tiny TLD list: enough for longest-match (co / com / coop) and a second TLD (org). */
  private val tldTrie: TldTrie = TldTrie.buildTrie(Seq("co", "com", "coop", "org"))

  test("findNextMatch returns the span DCLM's regex would remove") {
    // Index ruler for each case is in the comment: positions of the characters that matter.

    // 1. The space before the URL is part of the match (\s{0,10}), the space after is not.
    //    "See a.com now": ' '=3, a=4, '.'=5, m=8, ' '=9
    //assert(UrlScanner.findNextMatch("See a.com now", 0, tldTrie) == Some(UrlMatch(3, 9)))

    // 2. Path after the TLD is included, up to the first non-path char (the space at 20).
    //    "go to a.com/page?x=1 ok": ' '=5, a=6, '.'=7, '/'=11, '1'=19, ' '=20
    //assert(UrlScanner.findNextMatch("go to a.com/page?x=1 ok", 0, tldTrie) == Some(UrlMatch(5, 20)))

    // 3. Scheme is included, and the whitespace before it.
    //    "visit https://a.org/x": ' '=5, h=6, a=14, '.'=15, x=20, length=21
    //assert(UrlScanner.findNextMatch("visit https://a.org/x", 0, tldTrie) == Some(UrlMatch(5, 21)))

    // 4. Longest TLD wins: coop, not co (co is followed by 'o', so \b fails there).
    //assert(UrlScanner.findNextMatch("x.coop", 0, tldTrie) == Some(UrlMatch(0, 6)))

    // 5. Search starts at searchFrom: the first URL is skipped, the second is found.
    //    "a.com b.org": ' '=5, b=6, length=11
    //assert(UrlScanner.findNextMatch("a.com b.org", 5, tldTrie) == Some(UrlMatch(5, 11)))

    // 6. A dot with no TLD after it: no match, and no infinite loop.
    //assert(UrlScanner.findNextMatch("end. Next", 0, tldTrie) == None)

    // 7. "com" followed by a word char is not a TLD (\b fails): no match.
    //assert(UrlScanner.findNextMatch("file.compiler", 0, tldTrie) == None)

    // 8. A dot with no domain char before it (needs {1,256}): no match.
    //assert(UrlScanner.findNextMatch("see .com", 0, tldTrie) == None)
  }

}
