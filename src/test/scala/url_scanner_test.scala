package urlremoval

import org.scalatest.funsuite.AnyFunSuite

/**
 * One test for UrlScanner.findNextMatch, with expected values worked out from DCLM's URL regex.
 *
 * Run: sbt "testOnly urlremoval.UrlScannerFindNextMatchTest"
 */
class UrlScannerFindNextMatchTest extends AnyFunSuite {

  /**
   * A tiny TLD list: enough for longest-match (co / com / coop), a second TLD (org), and two real TLDs that end in a
   * non-word char: Bengali "বাংলা" (ends in a vowel sign, a combining mark) and Hebrew "ישראל" + U+200E (left-to-right
   * mark).
   */
  /** বাংলা ("Bangla"): a real Bengali TLD. Its last char is a vowel sign (a combining mark), not a word char. */
  val BengaliTld: String = "\u09ac\u09be\u0982\u09b2\u09be"

  /** ישראל ("Israel") + U+200E: a real Hebrew TLD. Its last char is the invisible left-to-right mark, not a word char. */
  val HebrewTld: String = "\u05d9\u05e9\u05e8\u05d0\u05dc\u200e"

  /** ² : a word char for Python's \w (Unicode category No, "Number, other"). */
  val SuperscriptTwo: String = "\u00b2"

  /** 닷넷 ("dot net"): a real Korean TLD. Non-ASCII, so the ASCII-only path step can't walk over it. */
  val KoreanTld: String = "\ub2f7\ub137"

  val tldTrie: TldTrie = TldTrie.buildTrie(Seq("co", "com", "coop", "org", BengaliTld, HebrewTld, KoreanTld))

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

  test("TLDs ending in a non-word char: Python's \\b needs a word char AFTER them") {
    // Expected values from DCLM's regex (Python re). The last TLD char is non-word, so \b holds only if the next char
    // IS a word char; a space, '/', or the end of the text means no boundary and no match.

    // Bengali TLD, then superscript two (a word char, category No): boundary, match. The URL ends before it.
    assert(UrlScanner.findNextMatch(s"a.$BengaliTld$SuperscriptTwo", 0, tldTrie) == Some(UrlMatch(0, 7)))
    // Bengali TLD, then '/': no boundary, no match.
    assert(UrlScanner.findNextMatch(s"a.$BengaliTld/x", 0, tldTrie) == None)
    // Bengali TLD at the end of the text: no boundary, no match.
    assert(UrlScanner.findNextMatch(s"a.$BengaliTld", 0, tldTrie) == None)
    // Hebrew TLD ending in U+200E, then '/': no boundary, no match.
    assert(UrlScanner.findNextMatch(s"a.$HebrewTld/x", 0, tldTrie) == None)
    // Hebrew TLD ending in U+200E, then a letter: boundary, match.
    assert(UrlScanner.findNextMatch(s"a.${HebrewTld}x", 0, tldTrie) == Some(UrlMatch(0, 9)))
  }

  test("multiple dots scenario: the URL ends at the LAST dot whose TLD matches, even a non-ASCII TLD like Korean") {
    // Expected values from DCLM's regex (Python re). DCLM's domain part [-a-zA-Z0-9@:%._\+~#=]{1,256} is greedy, so the
    // TLD is the last matching dot reachable over domain chars. The path step is ASCII-only, so it can't reach a
    // non-ASCII TLD on its own.

    // First dot .com matches, but the domain run continues to .닷넷: the URL ends after 닷넷, before the space.
    assert(UrlScanner.findNextMatch(s"x.com-y.$KoreanTld z", 0, tldTrie) == Some(UrlMatch(0, 10)))
    // Same, with a path after the Korean TLD and a leading space taken along.
    assert(UrlScanner.findNextMatch(s"see a.com.$KoreanTld/p now", 0, tldTrie) == Some(UrlMatch(3, 14)))
    // Two later matching dots (.org, then .닷넷): the LAST one wins, not the first.
    assert(UrlScanner.findNextMatch(s"x.com.org.$KoreanTld z", 0, tldTrie) == Some(UrlMatch(0, 12)))
    // '/' is not a domain char, so the domain can't reach .닷넷: the path stops at 닷 and 닷넷 stays.
    assert(UrlScanner.findNextMatch(s"a.com/x.$KoreanTld", 0, tldTrie) == Some(UrlMatch(0, 8)))
  }

}
