#!/usr/bin/env python3
"""Generate line-cleanup parity fixtures using DCLM's OFFICIAL implementation.

This script is the ORACLE for distributed_curator/quality/line_cleanup.py: it
runs DCLM's own ``modifiers.py`` and ``split_words`` on real DCLM-Pool text and
writes the expected outputs that test/unit_test/quality_line_cleanup_test.py
asserts against. It is run offline by a maintainer, never at test time.

Usage (any machine that can read the Common Crawl bucket, e.g. the EMR primary):

    git clone https://github.com/mlfoundations/dclm /tmp/dclm
    git -C /tmp/dclm checkout 361714bdd60bb9b7f4b2d8354cebbf0dec0c329e
    pip install fasttext beautifulsoup4 nltk unidecode uniseg lxml
    SHARD_PATH=$(aws s3 cp s3://commoncrawl/contrib/datacomp/DCLM-pool/jsonl.paths.gz - \
        | gunzip | grep "crawl=CC-MAIN-2022-49" | head -1)
    aws s3 cp "s3://commoncrawl/$SHARD_PATH" /tmp/dclm_pool_shard.jsonl.gz
    python scripts/generate_line_cleanup_fixtures.py /tmp/dclm /tmp/dclm_pool_shard.jsonl.gz

Why some imports are stubbed
----------------------------
Importing ``baselines.mappers.modifiers`` runs ``baselines/mappers/__init__.py``,
which imports every DCLM mapper, including KenLM, transformers and other
packages that the line modifiers never call. Modules that are not installed
are replaced by empty stubs so that the oracle needs only the packages above.
The functions used here (``uppercase_ratio_line_modifier``,
``numeric_ratio_line_modifier``, ``counter_line_modifier``,
``line_length_modifier``, ``substring_line_modifier``, ``split_words``) run
unmodified.

The script fails if any of the seven rules changed no document in the
selection, so the fixture always exercises every rule.
"""

from __future__ import annotations

import gzip
import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import sys
import types
from typing import Callable

FIXTURE_PATH: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "test", "unit_test", "fixtures", "line_cleanup_golden.json"
)
# DCLM commit the fixture was generated against (also pinned in the test docstring).
DCLM_COMMIT: str = "361714bdd60bb9b7f4b2d8354cebbf0dec0c329e"
# Documents read from the shard before selection.
MAX_DOCS_SCANNED: int = 20_000
# Documents whose text the cleanup changed, kept in the fixture.
CHANGED_DOCS_KEPT: int = 300
# Changed documents beyond CHANGED_DOCS_KEPT are still kept while a rule they hit has fewer hits than this.
MIN_HITS_PER_RULE: int = 3
# Documents the cleanup leaves unchanged, kept to pin the no-op path.
UNCHANGED_DOCS_KEPT: int = 100
# Longer documents are cut at the last newline before this many characters, to keep the fixture small.
MAX_DOC_CHARS: int = 3_000
# Parameters from dclm_baseline_refinedweb.yaml.
DCLM_MAX_UPPERCASE_LINE_RATIO: float = 0.5
DCLM_MAX_NUMERIC_LINE_RATIO: float = 0.999999
DCLM_MIN_LINE_WORDS: int = 2
DCLM_SUBSTRING_MAX_LINE_WORDS: int = 10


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


def _load_dclm(dclm_repo: str) -> tuple[types.ModuleType, Callable]:
    """Import DCLM's modifiers module and split_words from a checkout."""
    # Import the installed dependencies for real before the stub is active, so their own
    # optional imports still raise ImportError as they expect.
    for installed_module in ("bs4", "nltk", "unidecode", "uniseg.wordbreak", "fasttext"):
        importlib.import_module(installed_module)

    sys.meta_path.insert(0, _MissingModuleStub())
    sys.path.insert(0, dclm_repo)
    sys.path.insert(0, os.path.join(dclm_repo, "baselines"))
    from baselines.mappers import modifiers  # pylint: disable=import-outside-toplevel
    from baselines.mappers.core_utils import split_words  # pylint: disable=import-outside-toplevel

    return modifiers, split_words


def _dclm_rules(modifiers: types.ModuleType) -> list[tuple[str, Callable]]:
    """The seven line rules in DCLM's order, each taking and returning a list of pages."""
    return [
        ("uppercase", lambda page: modifiers.uppercase_ratio_line_modifier(page, DCLM_MAX_UPPERCASE_LINE_RATIO)),
        ("numeric", lambda page: modifiers.numeric_ratio_line_modifier(page, DCLM_MAX_NUMERIC_LINE_RATIO)),
        ("counter", modifiers.counter_line_modifier()),
        ("line_length", lambda page: modifiers.line_length_modifier(page, min_length=DCLM_MIN_LINE_WORDS)),
        (
            "items_in_cart",
            modifiers.substring_line_modifier(
                "items in cart", max_length=DCLM_SUBSTRING_MAX_LINE_WORDS, remove_substring_only=True
            ),
        ),
        (
            "read_more",
            modifiers.substring_line_modifier(
                "Read more...", max_length=DCLM_SUBSTRING_MAX_LINE_WORDS, location="suffix", remove_substring_only=True
            ),
        ),
        (
            "sign_in",
            modifiers.substring_line_modifier(
                "Sign-in", max_length=DCLM_SUBSTRING_MAX_LINE_WORDS, location="prefix", remove_substring_only=True
            ),
        ),
    ]


def _run_oracle(text: str, rules: list[tuple[str, Callable]], split_words: Callable) -> tuple[str, float, list[str]]:
    """DCLM's cleanup on one text: cleaned text, removed-word fraction, names of the rules that changed it."""
    words_before: int = len(split_words(text, ignore_punctuation=True))
    page: dict = {"text": text}
    fired_rules: list[str] = []
    for rule_name, rule_fn in rules:
        text_before_rule: str = page["text"]
        output_pages: list = rule_fn(page)
        if not output_pages:
            fired_rules.append(rule_name)
            return "", 1.0, fired_rules
        page = output_pages[0]
        if page["text"] != text_before_rule:
            fired_rules.append(rule_name)
    cleaned_text: str = page["text"]
    if words_before == 0:
        return cleaned_text, 1.0, fired_rules
    words_after: int = len(split_words(cleaned_text, ignore_punctuation=True))
    return cleaned_text, (words_before - words_after) / words_before, fired_rules


def _cut(text: str) -> str:
    """Cut a long document at the last newline before MAX_DOC_CHARS."""
    if len(text) <= MAX_DOC_CHARS:
        return text
    cut_index: int = text.rfind("\n", 0, MAX_DOC_CHARS)
    return text[:cut_index] if cut_index > 0 else text[:MAX_DOC_CHARS]


def main(dclm_repo: str, pool_shard_path: str) -> None:
    modifiers, split_words = _load_dclm(dclm_repo)
    rules: list[tuple[str, Callable]] = _dclm_rules(modifiers)
    changed_docs: list[dict] = []
    unchanged_docs: list[dict] = []
    rule_hits: dict[str, int] = {rule_name: 0 for rule_name, _ in rules}

    with gzip.open(pool_shard_path, "rt", encoding="utf-8") as shard_file:
        for line_index, line in enumerate(shard_file):
            if line_index >= MAX_DOCS_SCANNED:
                break
            text: str = _cut(json.loads(line)["text"])
            cleaned_text, removed_frac, fired_rules = _run_oracle(text, rules, split_words)
            fixture_doc: dict = {
                "doc_id": f"pool_{line_index:05d}",
                "text": text,
                "_derivation": f"DCLM {DCLM_COMMIT[:7]} modifiers.py; rules that changed the text: {fired_rules}",
                "expected": {"text_clean": cleaned_text, "q_line_removed_word_frac": removed_frac},
            }
            needs_coverage: bool = any(rule_hits[rule_name] < MIN_HITS_PER_RULE for rule_name in fired_rules)
            if fired_rules and (len(changed_docs) < CHANGED_DOCS_KEPT or needs_coverage):
                changed_docs.append(fixture_doc)
                for rule_name in fired_rules:
                    rule_hits[rule_name] += 1
            elif not fired_rules and len(unchanged_docs) < UNCHANGED_DOCS_KEPT:
                unchanged_docs.append(fixture_doc)

    print(f"rule hits in fixture: {rule_hits}")
    missing_rules: list[str] = [rule_name for rule_name, hits in rule_hits.items() if hits == 0]
    if missing_rules:
        sys.exit(
            f"No document in the selection exercises {missing_rules}; raise MAX_DOCS_SCANNED or CHANGED_DOCS_KEPT."
        )

    with open(FIXTURE_PATH, "w", encoding="utf-8") as fixture_file:
        json.dump(changed_docs + unchanged_docs, fixture_file, ensure_ascii=False, indent=1)
    print(f"wrote {len(changed_docs)} changed + {len(unchanged_docs)} unchanged documents to {FIXTURE_PATH}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: generate_line_cleanup_fixtures.py <dclm checkout> <DCLM-Pool .jsonl.gz shard>")
    main(sys.argv[1], sys.argv[2])
