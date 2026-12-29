#!/usr/bin/env python3
"""Generate URL-removal parity fixtures using DCLM's OFFICIAL implementation.

This script is the ORACLE for the upcoming distributed_curator/quality/url_removal.py: it runs
DCLM's own ``url_removal_modifier`` (baselines/mappers/modifiers.py, step 5 of
dclm_baseline_refinedweb.yaml) on real DCLM-Pool texts plus hand-made edge cases, and writes the
texts it produces. The parity test asserts against them. It is run offline by a maintainer, never
at test time.

DCLM's modifier, as written (we must reproduce it exactly):
- TLD (top-level domain, e.g. "com") removal runs only when ``tlds_regex.match(text)``: the text
  STARTS with one of the 1,590 IANA (Internet Assigned Numbers Authority) TLD strings,
  case-insensitively.
- The URL regex is case-sensitive, and eats up to 10 whitespace characters before each URL.
- IPv4 (dotted-quad address, e.g. 192.168.1.10) removal always runs.
- A text that ends up empty drops the document.

Usage (any machine that can read the Common Crawl bucket, e.g. the EMR primary):

    git clone https://github.com/mlfoundations/dclm /tmp/dclm
    git -C /tmp/dclm checkout 361714bdd60bb9b7f4b2d8354cebbf0dec0c329e
    pip install retrie
    aws s3 cp "s3://commoncrawl/contrib/datacomp/DCLM-pool/jsonl/crawl=CC-MAIN-2022-49/1669446706285.92/CC-MAIN-20221126080725-20221126110725-00000.jsonl.gz" \\
        /tmp/dclm_pool_shard.jsonl.gz
    python scripts/generate_url_removal_fixtures.py /tmp/dclm /tmp/dclm_pool_shard.jsonl.gz

The script fails if the selection has no changed text or no dropped document.
"""

from __future__ import annotations

import contextlib
import gzip
import importlib
import importlib.abc
import importlib.machinery
import json
import os
import random
import sys
import types
from typing import Callable

FIXTURE_PATH: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "test", "unit_test", "fixtures", "url_removal_golden.json"
)
# DCLM commit the fixture was generated against (also pinned in the test docstring).
DCLM_COMMIT: str = "361714bdd60bb9b7f4b2d8354cebbf0dec0c329e"
TLDS_PATH_IN_DCLM: str = "baselines/mappers/iana_tlds.txt"
# Documents read from the shard before selection.
MAX_DOCS_SCANNED: int = 20_000
# Texts are cut to this many characters (at a whitespace) to keep the fixture small; the gate
# only looks at the start of a text, which the cut keeps.
MAX_TEXT_CHARS: int = 3_000
# Real texts that DCLM changed, kept to pin URL and IPv4 removal on real web text.
CHANGED_TEXTS_KEPT: int = 60
# Real texts that DCLM left unchanged, kept to pin the no-match path (including closed gates).
UNCHANGED_TEXTS_KEPT: int = 20
# Fixed seed so a rerun on the same shard selects the same texts.
SAMPLE_SEED: int = 0
# Packages that baselines/mappers/__init__.py imports and that may be installed; see _load_dclm_modifier.
OPTIONAL_DCLM_MODULES: tuple[str, ...] = ("bs4", "nltk", "unidecode", "uniseg.wordbreak", "fasttext", "lxml")

# Hand-made texts for each quirk of DCLM's modifier.
EDGE_CASE_TEXTS: list[str] = [
    "The docs live at example.com/guide for now.",  # gate open: "Th" is a TLD
    "Hello, the docs live at example.com/guide for now.",  # gate closed: no TLD starts the text
    "1 see example.com/guide here.",  # starts with a digit: gate closed, URL kept
    "The site EXAMPLE.COM is upper case.",  # the URL regex is case-sensitive: kept
    "The link https://example.com/a?b=1&c=(2) ends here.",  # scheme, query, parentheses
    "The mirror ftp://files.example.org/pub is old.",  # ftp scheme
    "The line ends with a URL\n\n   \n example.com\nnext line",  # \s{0,10} eats the newlines before it
    "The space\u00a0example.com is a no-break space.",  # Unicode whitespace before a URL is eaten
    "The mail is user@example.com today.",  # "@" is in the URL character class
    "Version 1.2.3.4 is not an address.",  # the IPv4 regex matches any dotted quad
    "1 server 192.168.1.10 and http://10.0.0.1:8080/x went down.",  # IPv4 removed with the gate closed
    "The value 3.14 and the file report.pdf stay.",  # "pdf" is no TLD
    "The caf\u00e9.com domain and sub.example.co.uk path.",  # non-ASCII before ".com" is outside the class
    "example.com",  # gate closed ("ex..." starts no TLD): kept
    "  192.168.0.1  ",  # only the spaces after the address are left: kept
    "192.168.0.1",  # the whole text is an address: the document is dropped
    "info.example.com",  # gate open ("info" is a TLD), the whole text is a URL: dropped
]


class _MissingModuleStub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serve an empty module for any top-level package that is not installed."""

    def find_spec(self, fullname: str, path: object, target: object = None) -> importlib.machinery.ModuleSpec | None:
        top_level: str = fullname.split(".")[0]
        if top_level in ("baselines", "core") or top_level in sys.builtin_module_names:
            return None
        if importlib.machinery.PathFinder.find_spec(top_level) is not None:
            return None
        return importlib.machinery.ModuleSpec(fullname, self, is_package=True)

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        stub_module: types.ModuleType = types.ModuleType(spec.name)
        stub_module.__path__ = []
        stub_module.__getattr__ = lambda attr_name: lambda *args, **kwargs: None
        return stub_module

    def exec_module(self, module: types.ModuleType) -> None:
        return None


def _load_dclm_modifier(dclm_repo: str) -> Callable[[dict], list]:
    """DCLM's url_removal_modifier, with its TLD list read from the DCLM clone."""
    importlib.import_module("retrie")  # the only package url_removal_modifier needs
    # Import other installed packages for real before the stub is active, so their own
    # optional imports still raise ImportError as they expect.
    for optional_module in OPTIONAL_DCLM_MODULES:
        with contextlib.suppress(ImportError):
            importlib.import_module(optional_module)

    sys.meta_path.insert(0, _MissingModuleStub())
    sys.path.insert(0, dclm_repo)
    sys.path.insert(0, os.path.join(dclm_repo, "baselines"))  # DCLM imports `core.` from baselines/
    from baselines.mappers.modifiers import url_removal_modifier  # pylint: disable=import-outside-toplevel

    return url_removal_modifier(tlds_filepath=os.path.join(dclm_repo, TLDS_PATH_IN_DCLM))


def _dclm_output(text: str, modifier: Callable[[dict], list]) -> str | None:
    """The text DCLM keeps, or None when DCLM drops the document."""
    kept_pages: list = modifier({"text": text})
    return kept_pages[0]["text"] if kept_pages else None


def _cut(text: str) -> str:
    """At most MAX_TEXT_CHARS characters, cut at the last whitespace before the limit."""
    if len(text) <= MAX_TEXT_CHARS:
        return text
    cut_at: int = text.rfind(" ", 0, MAX_TEXT_CHARS)
    return text[: cut_at if cut_at > 0 else MAX_TEXT_CHARS]


def _shard_texts(shard_path: str) -> list[str]:
    texts: list[str] = []
    with gzip.open(shard_path, "rt", encoding="utf-8") as shard_file:
        for line in shard_file:
            text: str | None = json.loads(line).get("text")
            if isinstance(text, str) and text:
                texts.append(_cut(text))
            if len(texts) >= MAX_DOCS_SCANNED:
                break
    return texts


def main(dclm_repo: str, shard_path: str) -> None:
    modifier: Callable[[dict], list] = _load_dclm_modifier(dclm_repo)

    changed_cases: list[dict] = []
    unchanged_cases: list[dict] = []
    for text in _shard_texts(shard_path):
        expected: str | None = _dclm_output(text, modifier)
        case: dict = {"text": text, "expected": expected}
        (unchanged_cases if expected == text else changed_cases).append(case)

    rng: random.Random = random.Random(SAMPLE_SEED)
    rng.shuffle(changed_cases)
    rng.shuffle(unchanged_cases)
    edge_cases: list[dict] = [{"text": text, "expected": _dclm_output(text, modifier)} for text in EDGE_CASE_TEXTS]
    cases: list[dict] = changed_cases[:CHANGED_TEXTS_KEPT] + unchanged_cases[:UNCHANGED_TEXTS_KEPT] + edge_cases

    changed_count: int = sum(case["expected"] not in (case["text"], None) for case in cases)
    dropped_count: int = sum(case["expected"] is None for case in cases)
    print(f"real texts scanned: {len(changed_cases) + len(unchanged_cases)}, changed by DCLM: {len(changed_cases)}")
    print(f"fixture: {len(cases)} texts, {changed_count} changed, {dropped_count} dropped")
    if changed_count == 0 or dropped_count == 0:
        sys.exit("The fixture needs at least one changed text and one dropped document.")

    fixture: dict = {"dclm_commit": DCLM_COMMIT, "cases": cases}
    with open(FIXTURE_PATH, "w", encoding="utf-8") as fixture_file:
        json.dump(fixture, fixture_file, ensure_ascii=False, indent=1)
    print(f"Wrote {FIXTURE_PATH}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: generate_url_removal_fixtures.py DCLM_REPO SHARD_JSONL_GZ")
    main(sys.argv[1], sys.argv[2])
