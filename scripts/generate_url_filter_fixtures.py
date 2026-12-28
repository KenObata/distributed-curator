#!/usr/bin/env python3
"""Generate URL-filter parity fixtures using DCLM's OFFICIAL implementation.

This script is the ORACLE for distributed_curator/quality/url_filter.py: it runs DCLM's own
``url_substring_filter`` (baselines/mappers/filters/metadata_filters.py) with the four settings
of dclm_baseline_refinedweb.yaml, on real DCLM-Pool URLs plus hand-made edge cases, and writes
the verdicts that test/unit_test/url_filter_test.py asserts against. It is run offline by a
maintainer, never at test time.

Usage (any machine that can read the Common Crawl bucket, e.g. the EMR primary):

    git clone https://github.com/mlfoundations/dclm /tmp/dclm
    git -C /tmp/dclm checkout 361714bdd60bb9b7f4b2d8354cebbf0dec0c329e
    pip install retrie
    curl -L -o /tmp/refinedweb_banned_domains_curated.txt \
        https://huggingface.co/datasets/mlfoundations/refinedweb_banned_domains_curated/resolve/main/refinedweb_banned_domains_curated.txt
    SHARD_PATH=$(aws s3 cp s3://commoncrawl/contrib/datacomp/DCLM-pool/jsonl.paths.gz - \
        | gunzip | grep "^contrib/.*/jsonl/crawl=CC-MAIN-2022-49/" | head -1)
    aws s3 cp "s3://commoncrawl/$SHARD_PATH" /tmp/dclm_pool_shard.jsonl.gz
    python scripts/generate_url_filter_fixtures.py /tmp/dclm /tmp/dclm_pool_shard.jsonl.gz \
        /tmp/refinedweb_banned_domains_curated.txt

The domain list (118 MB) is not committed. The fixture keeps only the list entries that some
fixture URL hits, which is enough: a URL is banned by the full list exactly when it is banned by
the entries it hits.

The script fails if any of the four filters drops no URL in the selection.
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
from urllib.parse import urlparse

FIXTURE_PATH: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "test", "unit_test", "fixtures", "url_filter_golden.json"
)
# DCLM commit the fixture was generated against (also pinned in the test docstring).
DCLM_COMMIT: str = "361714bdd60bb9b7f4b2d8354cebbf0dec0c329e"
BANLIST_DIR: str = "baselines/mappers/banlists"
# URLs read from the shard before selection.
MAX_URLS_SCANNED: int = 200_000
# URLs that at least one filter drops, kept in the fixture.
BANNED_URLS_KEPT: int = 300
# Banned URLs beyond BANNED_URLS_KEPT are still kept while a filter they hit has fewer hits than this.
MIN_HITS_PER_FILTER: int = 3
# URLs that pass every filter, kept to pin the no-match path.
CLEAN_URLS_KEPT: int = 200
# Fixed seed so a rerun on the same shard selects the same URLs.
SAMPLE_SEED: int = 0
# Words per list used to build the hand-made cases.
WORDS_PER_LIST_IN_EDGE_CASES: int = 3
FILTER_NAMES: tuple[str, ...] = ("banned_domain", "strict", "hard", "soft")
# Packages that baselines/mappers/__init__.py imports and that may be installed; see _load_dclm_filters.
OPTIONAL_DCLM_MODULES: tuple[str, ...] = ("bs4", "nltk", "unidecode", "uniseg.wordbreak", "fasttext")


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


def _load_dclm_filters(dclm_repo: str, banned_domains_path: str) -> dict[str, Callable[[dict], list]]:
    """DCLM's four url_substring_filter steps, configured as in dclm_baseline_refinedweb.yaml."""
    importlib.import_module("retrie")  # the only package url_substring_filter needs
    # Import other installed packages for real before the stub is active, so their own
    # optional imports still raise ImportError as they expect.
    for optional_module in OPTIONAL_DCLM_MODULES:
        with contextlib.suppress(ImportError):
            importlib.import_module(optional_module)

    sys.meta_path.insert(0, _MissingModuleStub())
    sys.path.insert(0, dclm_repo)
    sys.path.insert(0, os.path.join(dclm_repo, "baselines"))  # DCLM imports `core.` from baselines/
    from baselines.mappers.filters.metadata_filters import (  # pylint: disable=import-outside-toplevel
        url_substring_filter,
    )

    def banlist(name: str) -> str:
        return os.path.join(dclm_repo, BANLIST_DIR, name)

    return {
        "banned_domain": url_substring_filter(
            banlist_from_fname=banned_domains_path, exact_domain_match=True, ignore_chars=["www"]
        ),
        "strict": url_substring_filter(
            banlist_from_fname=banlist("refinedweb_banned_words_strict_reverse_engineered.txt"),
            ignore_chars=["-", "."],
        ),
        "hard": url_substring_filter(
            banlist_from_fname=banlist("refinedweb_banned_words_hard_reverse_engineered.txt"),
            match_substrings=False,
        ),
        "soft": url_substring_filter(
            banlist_from_fname=banlist("refinedweb_banned_words_soft_reverse_engineered.txt"),
            num_banned_substrs=2,
            match_substrings=False,
        ),
    }


def _verdicts(url: str, dclm_filters: dict[str, Callable[[dict], list]]) -> dict[str, bool]:
    """True where DCLM drops the URL (each filter on its own, not as a cascade)."""
    return {name: not filter_fn({"url": url}) for name, filter_fn in dclm_filters.items()}


def _read_list(path: str) -> list[str]:
    with open(path, encoding="utf-8") as list_file:
        return list_file.read().splitlines()


def _edge_case_urls(dclm_repo: str) -> list[str]:
    """Hand-made URLs for parsing quirks and for every list's matching rule."""
    urls: list[str] = [
        "https://example.com/",
        "HTTPS://WWW.Example.COM/Path",
        "https://awwwards.com/",  # "www" removed inside a word -> "aards.com"
        "https://user:pass@example.com:8080/x",  # netloc keeps userinfo and port
        "//example.com/no-scheme",
        "example.com/no-slashes",
        "  https://example.com/leading-spaces",
        "https://exa\tmple.com/tab-in-host",
        "ftp://files.example.org/pub",
        "https://example.com/path?query=1#fragment",
        "https://xn--bcher-kva.example/",
        "https://例え.jp/パス",
    ]
    for list_name in ("strict", "hard", "soft"):
        words: list[str] = _read_list(
            os.path.join(dclm_repo, BANLIST_DIR, f"refinedweb_banned_words_{list_name}_reverse_engineered.txt")
        )
        for word in words[:WORDS_PER_LIST_IN_EDGE_CASES]:
            urls += [
                f"https://example.com/{word}",  # whole word
                f"https://example.com/x{word}x",  # inside a longer word
                f"https://example.com/{word.upper()}/page",  # upper case
                f"https://{word}.example.com/",  # in the host
                f"https://example.com/{word[:1]}-{word[1:]}.{word[1:]}",  # split by "-" and "."
                f"https://example.com/{word}_{word}",  # "_" is a word character
            ]
        urls.append(f"https://example.com/{words[0]}/{words[1]}")  # two distinct words
        urls.append(f"https://example.com/{words[0]}/{words[0]}")  # one word twice
    return urls


def _shard_urls(shard_path: str) -> list[str]:
    urls: list[str] = []
    with gzip.open(shard_path, "rt", encoding="utf-8") as shard_file:
        for line in shard_file:
            record: dict = json.loads(line)
            # DCLM-Pool records keep the URL only in metadata["WARC-Target-URI"].
            url: str | None = record.get("url") or record.get("metadata", {}).get("WARC-Target-URI")
            if isinstance(url, str):
                urls.append(url)
            if len(urls) >= MAX_URLS_SCANNED:
                break
    return urls


def _domain_key(url: str) -> str:
    """The key DCLM looks up in the domain list (exact_domain_match=True, ignore_chars=["www"])."""
    return urlparse(url).netloc.lower().replace("www", "")


def main(dclm_repo: str, shard_path: str, banned_domains_path: str) -> None:
    dclm_filters: dict[str, Callable[[dict], list]] = _load_dclm_filters(dclm_repo, banned_domains_path)
    banned_domains: set[str] = {domain.lower() for domain in _read_list(banned_domains_path)}

    banned_cases: list[dict] = []
    clean_cases: list[dict] = []
    hits_per_filter: dict[str, int] = dict.fromkeys(FILTER_NAMES, 0)
    for url in _shard_urls(shard_path):
        verdicts: dict[str, bool] = _verdicts(url, dclm_filters)
        case: dict = {"url": url, **verdicts}
        if not any(verdicts.values()):
            clean_cases.append(case)
            continue
        needs_more_hits: bool = any(
            verdicts[name] and hits_per_filter[name] < MIN_HITS_PER_FILTER for name in FILTER_NAMES
        )
        if len(banned_cases) < BANNED_URLS_KEPT or needs_more_hits:
            banned_cases.append(case)
            for name in FILTER_NAMES:
                hits_per_filter[name] += verdicts[name]

    random.Random(SAMPLE_SEED).shuffle(clean_cases)
    edge_cases: list[dict] = [{"url": url, **_verdicts(url, dclm_filters)} for url in _edge_case_urls(dclm_repo)]
    cases: list[dict] = banned_cases + clean_cases[:CLEAN_URLS_KEPT] + edge_cases

    for name in FILTER_NAMES:
        hit_count: int = sum(case[name] for case in cases)
        print(f"{name:>14}: {hit_count} URLs dropped")
        if hit_count == 0:
            sys.exit(f"No fixture URL is dropped by the {name} filter; scan more URLs.")

    hit_domains: list[str] = sorted({_domain_key(case["url"]) for case in cases} & banned_domains)
    fixture: dict = {"dclm_commit": DCLM_COMMIT, "banned_domains": hit_domains, "cases": cases}
    with open(FIXTURE_PATH, "w", encoding="utf-8") as fixture_file:
        json.dump(fixture, fixture_file, ensure_ascii=False, indent=1)
    print(f"Wrote {len(cases)} URLs and {len(hit_domains)} banned domains to {FIXTURE_PATH}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: generate_url_filter_fixtures.py DCLM_REPO SHARD_JSONL_GZ BANNED_DOMAINS_TXT")
    main(sys.argv[1], sys.argv[2], sys.argv[3])
