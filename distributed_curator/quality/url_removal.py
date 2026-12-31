"""DCLM's URL removal: delete URLs and IPv4 addresses from the document text.

Reproduces ``url_removal_modifier`` (step 5 of DCLM's ``dclm_baseline_refinedweb.yaml``,
mlfoundations/dclm@361714b, ``baselines/mappers/modifiers.py``) in Spark SQL only (no Python UDF).
It runs on every document (DCLM puts it before LID, language identification), so it stays in the JVM.

DCLM's behavior, kept exactly, quirks included:

1. TLD gate: URL removal runs only when the text STARTS with one of the 1,590 IANA TLD strings
   (TLD: top-level domain such as "com"; IANA: Internet Assigned Numbers Authority, which keeps the
   list), case-insensitively. DCLM uses ``re.match``, which only looks at position 0, so "The ..."
   opens the gate ("th" is a TLD) and "Hello ..." keeps every URL.
2. URL regex: up to 10 whitespace characters, an optional http/https/ftp scheme, then
   ``name.<TLD>`` and the path. Case-sensitive, so ".COM" is kept.
3. IPv4 regex (dotted-quad address such as 192.168.1.10): always runs, gate or not.
4. DCLM drops a document whose text ends up empty.

Column added (the scorer drops no rows):
- ``text_no_url``: the text after removal; NULL when the text is NULL

In a pipeline, the ScorerStep is this function, and DCLM's drop is a FilterStep after it (it also
drops NULL texts, which DCLM's pool doesn't have)::

    ScorerStep("url_removal", compute_url_removal), # a new col text_no_url.
    FilterStep("url_removal_not_empty", "text_no_url <> ''"),

Later steps read the cleaned text with ``text_column="text_no_url"``.

The Java patterns are built to match Python's ``re`` where the two differ: Python's ``\\s`` and
``\\b`` are spelled out as explicit character classes, and each TLD goes through ``re.escape``
first, as DCLM does before handing the list to retrie (which escapes it again).
"""

from __future__ import annotations

import re
from importlib import resources

import pyspark.sql.functions as F
from pyspark.sql import Column, DataFrame, SparkSession

from distributed_curator.quality.fasttext_scoring import _jvm
from distributed_curator.quality.url_filter import _PYTHON_WORD_BOUNDARY, _escape_java_regex

TEXT_NO_URL_COLUMN: str = "text_no_url"

_TLDS_FILE: str = "iana_tlds.txt"

# Python's \s on str: every character for which str.isspace() is true. Java's \s is ASCII only, and
# (?U)\s leaves out \x1c-\x1f, which Python counts as whitespace.
_PYTHON_WHITESPACE: str = r"[\t\n\x0b\x0c\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]"
# DCLM: \s{0,10} before each URL or address, so up to 10 whitespace characters go with it.
_LEADING_WHITESPACE: str = f"{_PYTHON_WHITESPACE}{{0,10}}"

# DCLM's url_regex around the TLD alternation, with \s and \b as above. The character classes are ASCII,
# where Java and Python agree.
_URL_PREFIX: str = r"(?:((https?|ftp)://))?[-a-zA-Z0-9@:%._\+~#=]{1,256}\."
_URL_SUFFIX: str = r"([-a-zA-Z0-9()@:%_\+.~#?&//=]*)"
# DCLM's ipv4_regex.
_IPV4_BODY: str = r"((https?|ftp)://)?(?:[0-2]?[0-9]{1,2}\.){3}[0-2]?[0-9]{1,2}[-a-zA-Z0-9()@:%_\+.~#?&//=]*"

# i=re.IGNORECASE | u=re.UNICODE; the URL and IPv4 regexes have no flags.
_GATE_FLAGS: str = "(?iu)"

# One trie node: each next character maps to its child node. _TRIE_WORD_END marks that a word ends here.
_TrieNode = dict[str, "_TrieNode"]
# Key that marks the end of a word in a trie node; no character is the empty string, so it can't clash.
_TRIE_WORD_END: str = ""

URL_REMOVAL_UDF_NAME = "url_removal"


def _load_tlds() -> list[str]:
    """DCLM's TLD list, one per line, read like DCLM: file.read().splitlines()."""
    text: str = (
        resources.files("distributed_curator.quality").joinpath("banlists").joinpath(_TLDS_FILE).read_text("utf-8")
    )
    return text.splitlines()


def _trie_to_java_regex(node: _TrieNode) -> str | None:
    """
    Goal of this function is to return java regex str from TrieNode.
    This is helper for _build_tld_alternation().
    Children are tried in sorted order; children with no deeper branch merge into a character class;
    a word that ends here makes the rest optional, and the optional part is greedy, so the longest
    word wins and shorter ones are tried on backtracking, exactly as DCLM's retrie regex does.
    None for a node with nothing below it.

    ex) {"c": {"o": {"": {}, "m": {"": {}}, "o": {"p": {"": {}}}}}} -> "co(?:(?:m|op))?"
    """
    if not node or (len(node) == 1 and _TRIE_WORD_END in node):
        return None
    deeper_branches: list[str] = []
    single_chars: list[str] = []
    for char in sorted(node):
        if char == _TRIE_WORD_END:
            continue
        child_regex: str | None = _trie_to_java_regex(node[char])
        if child_regex is None:
            single_chars.append(_escape_java_regex(char))
        else:
            deeper_branches.append(_escape_java_regex(char) + child_regex)
    branches: list[str] = list(deeper_branches)
    if single_chars:
        branches.append(single_chars[0] if len(single_chars) == 1 else "[" + "".join(single_chars) + "]")
    regex: str = branches[0] if len(branches) == 1 else "(?:" + "|".join(sorted(branches)) + ")"
    if _TRIE_WORD_END in node:
        regex = regex + "?" if not deeper_branches else "(?:" + regex + ")?"
    return regex


def _build_trie(words: list[str]) -> _TrieNode:
    """
    A character trie of the words.

    ex) ["co", "com", "coop"] -> {"c": {"o": {"": {}, "m": {"": {}}, "o": {"p": {"": {}}}}}}
    """
    root: _TrieNode = {}
    for word in words:
        node: _TrieNode = root
        for char in word:
            node = node.setdefault(char, {})
        node[_TRIE_WORD_END] = {}
    return root


def _build_tld_alternation() -> str:
    """
    Goal of this function is to return a regex string from the TLD (top-level domain) pool.
    We mirror DCLM by using a trie data structure, the same shape that DCLM's retrie builds.
    DCLM passes re.escape(tld) to retrie, which escapes again, so each entry matches the text of
    re.escape(tld) literally. The trie prefers the longest entry at a position and backtracks to
    shorter ones, exactly as retrie's regex does.

    ex)
    input from iana_tlds.txt: com, co, coop, org, com
    output: (?:coop|com|org|co)
    """
    literals: list[str] = sorted({re.escape(tld) for tld in _load_tlds()})
    node: _TrieNode = _build_trie(literals)
    return "(?:" + (_trie_to_java_regex(node=node) or "") + ")"


def _build_gate_pattern() -> str:
    """tlds_regex.match(text): the text starts with a TLD, case-insensitively.
    Note: gate does not remove, it only tells if we proceed to next URL remove stage.
    ex) "The docs live at example.com/guide for now."
    => True: the text starts with "Th", and "th" is a TLD
    (any TLD that the text starts with counts, of any length)
    """
    return f"{_GATE_FLAGS}^{_build_tld_alternation()}"


def _build_url_pattern() -> str:
    """DCLM's url_regex: case-sensitive, with Python's \\s and \\b spelled out.
    Note: we only build regex pattern. This step does not remove.
    F.regexp_replace() does remove.
    ex) The docs live at example.com/guide for now.
    => The docs live at for now.
    """
    return f"{_LEADING_WHITESPACE}{_URL_PREFIX}({_build_tld_alternation()}){_PYTHON_WORD_BOUNDARY}{_URL_SUFFIX}"


def _build_ipv4_pattern() -> str:
    """DCLM's ipv4_regex, with Python's \\s and \\b spelled out.

    ex) 1 server 192.168.1.10 and http://10.0.0.1:8080/x went down.
    => 1 server and went down.
    """
    return f"{_LEADING_WHITESPACE}{_PYTHON_WORD_BOUNDARY}{_IPV4_BODY}"


def compute_url_removal(input_df: DataFrame, text_column: str = "text") -> DataFrame:
    """
    This is the user facing entry function. This function runs following function as Spark SQL.
    - _build_gate_pattern
    - call UDF URL_REMOVAL_UDF_NAME
    Then the UDF does next 2 removals and output a new col, TEXT_NO_URL_COLUMN:
    - _build_url_pattern (result of gate determines run this remove stage or not)
    - _build_ipv4_pattern (not impacted by the result of gate)

    Data contract:
    - ScorerStep fn: append text_no_url. Drops no rows.
    """
    spark: SparkSession = input_df.sparkSession

    # Diff b/w passing tld_literals to registerUdf vs F.call_function
    # F.call_function will create tld_literals per row, registerUdf creates them per task
    # Also, call_function only takes Columns
    tld_literals: list[str] = sorted({re.escape(tld) for tld in _load_tlds()})
    _jvm(spark).urlremoval.UrlRemovalUDF.registerUdf(spark._jsparkSession, tld_literals)

    # prepping ...
    text_col_obj: Column = F.col(text_column)
    gate_condition: Column = text_col_obj.rlike(_build_gate_pattern())  # Column[boolean]

    # In SQL: `CASE WHEN text RLIKE '<gate>' THEN regexp_replace(text, '<url>', '') ELSE text END`
    # after_urls: Column = F.when(
    #    gate_condition, F.regexp_replace(string=text_col_obj, pattern=_build_url_pattern(), replacement="")
    # ).otherwise(text_col_obj)
    # return input_df.withColumn(
    #    TEXT_NO_URL_COLUMN, F.regexp_replace(string=after_urls, pattern=_build_ipv4_pattern(), replacement="")
    # )
    return input_df.withColumn(
        TEXT_NO_URL_COLUMN,
        F.regexp_replace(
            # 1. UDF - URL removal
            F.when(
                gate_condition,
                F.call_function(
                    URL_REMOVAL_UDF_NAME,
                    text_col_obj,  # text=text
                ),
            ).otherwise(text_col_obj),
            # 2. further remove ipv4
            _build_ipv4_pattern(),
            "",
        ),
    )
