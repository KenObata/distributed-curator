package urlremoval

import org.scalatest.funsuite.AnyFunSuite

/**
 * One test for UrlScanner.findNextMatch, with expected values worked out from DCLM's URL regex.
 *
 * Run: sbt "testOnly urlremoval.UrlScannerFindNextMatchTest"
 */
class UrlScannerFindNextMatchTest extends AnyFunSuite {

  /** A tiny TLD list: enough for longest-match (co / com / coop) and a second TLD (org). */
  val tldTrie: TldTrie = TldTrie.buildTrie(Seq("co", "com", "coop", "org"))

  test("findNextMatch() parity test against DCLM's regex") {
    // Index ruler for each case is in the comment: positions of the characters that matter.

    // 1. The space before the URL is part of the match (\s{0,10}), the space after is not.
    //    "See a.com now": ' '=3, a=4, '.'=5, m=8, ' '=9
    assert(UrlScanner.findNextMatch("See a.com now", 0, tldTrie) == Some(UrlMatch(3, 9)))

    // 2. Path after the TLD is included, up to the first non-path char (the space at 20).
    //    "go to a.com/page?x=1 ok": ' '=5, a=6, '.'=7, '/'=11, '1'=19, ' '=20
    assert(UrlScanner.findNextMatch("go to a.com/page?x=1 ok", 0, tldTrie) == Some(UrlMatch(5, 20)))

    // 3. Scheme is included, and the whitespace before it.
    //    "visit https://a.org/x": ' '=5, h=6, a=14, '.'=15, x=20, length=21
    assert(UrlScanner.findNextMatch("visit https://a.org/x", 0, tldTrie) == Some(UrlMatch(5, 21)))

    // 4. Longest TLD wins: coop, not co (co is followed by 'o', so \b fails there).
    assert(UrlScanner.findNextMatch("x.coop", 0, tldTrie) == Some(UrlMatch(0, 6)))

    // 5. Search starts at searchFrom: the first URL is skipped, the second is found.
    //    "a.com b.org": ' '=5, b=6, length=11
    assert(UrlScanner.findNextMatch("a.com b.org", 5, tldTrie) == Some(UrlMatch(5, 11)))

    // 6. A dot with no TLD after it: no match, and no infinite loop.
    assert(UrlScanner.findNextMatch("end. Next", 0, tldTrie) == None)

    // 7. "com" followed by a word char is not a TLD (\b fails): no match.
    assert(UrlScanner.findNextMatch("file.compiler", 0, tldTrie) == None)

    // 8. A dot with no domain char before it (needs {1,256}): no match.
    assert(UrlScanner.findNextMatch("see .com", 0, tldTrie) == None)

    // 9. A skipped dot (TLD matches, but no domain char before it) must not leak into the next match:
    //    its scheme and path are not part of the real URL found later.
    //    "see http://.com and a.org": ' '=19, a=20, '.'=21, length=25
    assert(UrlScanner.findNextMatch("see http://.com and a.org", 0, tldTrie) == Some(UrlMatch(19, 25)))
    //    "see .com/x and a.org": ' '=14, a=15, length=20
    assert(UrlScanner.findNextMatch("see .com/x and a.org", 0, tldTrie) == Some(UrlMatch(14, 20)))
  }

  test("removeUrls(doc, tldTrie) parity against DCLM's regex") {
    // 1. Two URLs in the middle: each takes its leading space with it.
    assert(UrlScanner.removeUrls("See a.com and b.org now", tldTrie) == "See and now")

    // 2. No URL: the same String object comes back (no copy).
    val noUrlDoc: String = "no links here"
    assert(UrlScanner.removeUrls(noUrlDoc, tldTrie) eq noUrlDoc)

    // 3. URL at the very start: the text after it stays, including its leading space.
    assert(UrlScanner.removeUrls("a.com is here", tldTrie) == " is here")

    // 4. URL at the very end, with scheme and path.
    assert(UrlScanner.removeUrls("visit https://a.org/x", tldTrie) == "visit")

    // 5. The whole doc is one URL: empty result (the caller's filter drops it).
    assert(UrlScanner.removeUrls("a.com", tldTrie) == "")

    // 6. Two URLs back to back: nothing left.
    assert(UrlScanner.removeUrls("a.com b.org", tldTrie) == "")

    // 7. A dot with no domain char before it is kept; the real URL after it is removed.
    assert(UrlScanner.removeUrls("see .com and x.coop!", tldTrie) == "see .com and!")

    // 8. A skipped dot with a scheme or path around it stays; only the real URL after it goes.
    assert(UrlScanner.removeUrls("see http://.com and a.org", tldTrie) == "see http://.com and")
    assert(UrlScanner.removeUrls("see .com/x and a.org", tldTrie) == "see .com/x and")
  }

}
