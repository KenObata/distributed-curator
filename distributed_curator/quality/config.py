"""Configuration for the heuristic quality-scoring layer.

Thresholds and rule definitions follow the published references:
- Gopher (Rae et al. 2021, arXiv:2112.11446, Table A1)
- The datatrove reimplementation (huggingface/datatrove,
  pipeline/filters/gopher_quality_filter.py and gopher_repetition_filter.py),
  which is the comparison target for the Phase 5 benchmark.

This module emits *scores*, never pass/fail decisions. The reference
thresholds are documented per column in heuristics.py docstrings so users
can apply them in the separate filter step.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import ClassVar

# Gopher stop words (Rae et al. 2021 / datatrove STOP_WORDS).
# NOTE: membership is checked case-sensitively against distinct words,
# matching datatrove's set(words) intersection semantics.
GOPHER_STOP_WORDS: tuple[str, ...] = ("the", "be", "to", "of", "and", "that", "have", "with")

# Punctuation set copied verbatim from datatrove.utils.text.PUNCTUATION_SET
# (PUNCTUATION string + TERMINAL_PUNCTUATION set + C0/C1 control characters),
# stored as sorted Unicode codepoints. 281 characters.
# A word is a "symbol word" iff every character is in this set; word-count and
# mean-word-length rules operate on non-symbol words only (datatrove parity).
_PUNCTUATION_CODEPOINTS: tuple[int, ...] = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    11,
    12,
    13,
    14,
    15,
    16,
    17,
    18,
    19,
    20,
    21,
    22,
    23,
    24,
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    33,
    34,
    35,
    36,
    37,
    38,
    39,
    40,
    41,
    42,
    43,
    44,
    45,
    46,
    47,
    58,
    59,
    60,
    61,
    62,
    63,
    64,
    91,
    92,
    93,
    94,
    95,
    96,
    123,
    124,
    125,
    126,
    127,
    128,
    129,
    130,
    131,
    132,
    133,
    134,
    135,
    136,
    137,
    138,
    139,
    140,
    141,
    142,
    143,
    144,
    145,
    146,
    147,
    148,
    149,
    150,
    151,
    152,
    153,
    154,
    155,
    156,
    157,
    158,
    159,
    171,
    180,
    187,
    1417,
    1565,
    1566,
    1567,
    1748,
    1792,
    1793,
    1794,
    2041,
    2103,
    2105,
    2109,
    2110,
    2404,
    2405,
    4170,
    4171,
    4962,
    4967,
    4968,
    5742,
    5941,
    5942,
    6100,
    6101,
    6102,
    6105,
    6106,
    6147,
    6153,
    6468,
    6469,
    6824,
    6825,
    6826,
    6827,
    7002,
    7003,
    7006,
    7007,
    7037,
    7038,
    7227,
    7228,
    7294,
    7295,
    8211,
    8212,
    8217,
    8220,
    8221,
    8222,
    8230,
    8252,
    8253,
    8263,
    8264,
    8265,
    8758,
    9473,
    9658,
    11822,
    11836,
    11859,
    11860,
    12289,
    12290,
    12296,
    12297,
    12298,
    12299,
    12300,
    12301,
    12304,
    12305,
    42239,
    42510,
    42511,
    42739,
    42743,
    43126,
    43127,
    43214,
    43215,
    43311,
    43464,
    43465,
    43613,
    43614,
    43615,
    43760,
    43761,
    44011,
    65106,
    65110,
    65111,
    65281,
    65285,
    65288,
    65289,
    65292,
    65294,
    65297,
    65306,
    65307,
    65311,
    65374,
    65377,
    68182,
    68183,
    69461,
    69462,
    69463,
    69464,
    69465,
    69510,
    69511,
    69512,
    69513,
    69703,
    69704,
    69822,
    69823,
    69824,
    69825,
    69953,
    69954,
    69955,
    70085,
    70086,
    70093,
    70110,
    70111,
    70200,
    70201,
    70203,
    70204,
    70313,
    70731,
    70732,
    71106,
    71107,
    71113,
    71114,
    71115,
    71116,
    71117,
    71118,
    71119,
    71120,
    71121,
    71122,
    71123,
    71124,
    71125,
    71126,
    71127,
    71233,
    71234,
    71484,
    71485,
    71486,
    72004,
    72006,
    72258,
    72259,
    72347,
    72348,
    72769,
    72770,
    73463,
    73464,
    73539,
    73540,
    92782,
    92783,
    92917,
    92983,
    92984,
    92996,
    93848,
    113823,
    121480,
)

PUNCTUATION_CHARS: frozenset[str] = frozenset(chr(c) for c in _PUNCTUATION_CODEPOINTS)

# Single string of all punctuation chars, for Spark's translate() which maps
# characters by Unicode codepoint (handles supplementary-plane chars). Used to
# detect symbol-only words: length(translate(word, PUNCTUATION_STRING, '')) == 0.
# Chosen over an rlike character class: 2.1x faster in benchmarks, no regex
# escaping concerns.
PUNCTUATION_STRING: str = "".join(chr(c) for c in _PUNCTUATION_CODEPOINTS)


@dataclass(frozen=True)
class HeuristicConfig:
    """Enable/disable flags and parameters for each heuristic rule group.

    Each ``enable_*`` flag controls one group of output columns (see
    heuristics.py for the column <-> group mapping). Disabled groups emit no
    columns. All groups are enabled by default.
    """

    enable_word_count: bool = True
    enable_mean_word_length: bool = True
    enable_symbol_ratios: bool = True
    enable_line_format_fractions: bool = True  # bullet-start / ellipsis-end line fractions
    enable_alpha_word_fraction: bool = True
    enable_stop_words: bool = True
    enable_dup_lines_paragraphs: bool = True
    enable_ngram_repetition: bool = True  # kernel-only (see NATIVE_UNSUPPORTED_GROUPS)

    stop_words: tuple[str, ...] = GOPHER_STOP_WORDS
    bullet_prefixes: tuple[str, ...] = ("\u2022", "-")  # placeholder, fixed below
    ellipsis_suffixes: tuple[str, ...] = ("...", "\u2026")  # placeholder, fixed below


@dataclass(frozen=True)
class FastTextConfig:
    """Model paths and label names for the fastText scoring layer.

    Model files are NEVER vendored in this repo (2.39 GB for the DCLM
    classifier, ~126 MB for lid.176.bin) and are not downloaded automatically.
    See docs/fasttext.md for download instructions, sizes, and licenses. Paths
    must resolve on every executor.

    quality_artifact_dir must be an absolute local path, e.g. "/mnt/models/oh-eli5".
    The driver and executors have different working directories, so
    compute_fasttext_quality_scores_jvm raises ValueError on a relative path.

    config.quality_artifact_dir contains:
    - manifest.json
    - vocab.txt
    - labels.txt
    - input_matrix.f32
    - output_matrix.f32
    """

    quality_artifact_dir: str | None = None
    lid_model_path: str | None = None

    # DCLM's published threshold for the OH2.5+ELI5 classifier. Documented for
    # reference only: this layer emits scores; filtering is a separate step.
    # ClassVar enforces that: you can read FastTextConfig.DCLM_REFERENCE_THRESHOLD
    # or some_config.DCLM_REFERENCE_THRESHOLD, but you can't pass it in or accidentally override it

    # TLDR: fast text emits quality score, and its top 10% is 0.018112
    DCLM_REFERENCE_THRESHOLD: ClassVar[float] = 0.018112


class PhraseLocation(str, Enum):
    """
    It means where are these phrase appear as target to remove from input doc.
    """

    ANY = "any"
    SUFFIX = "suffix"
    PREFIX = "prefix"


@dataclass(frozen=True)
class BannedPhrase:
    """
    One phrase we remove in a doc, and where in the line it must appear.
    """

    phrase: str
    location: PhraseLocation = PhraseLocation.ANY

    def __post_init__(self) -> None:
        """This is for validation.
        Check location is one of Enum.
        """
        if not isinstance(self.location, PhraseLocation):
            raise TypeError(f"location must be a PhraseLocation (e.g. PhraseLocation.PREFIX), got {self.location!r}")


@dataclass(frozen=True)
class LineCleanupConfig:
    """
    Goal of LineCleanup is to remove a line, not a doc.
    Dropping a doc is done by each filter step.

    Defaults reproduce DCLM's dclm_baseline_refinedweb.yaml (steps 18-26) at
    mlfoundations/dclm@361714b.
    """

    # Too many uppercase line: drop a line if uppercase chars / line length exceeds this.
    max_uppercase_line_ratio: float = 0.5
    # drop lines made only of digits.
    max_numeric_line_ratio: float = 0.999999
    # drop lines like "3 likes" or "1.2K views".
    remove_counter_lines: bool = True
    # drop non-empty lines with fewer words than this.
    min_line_words: int = 2

    # We will remove these phrases.
    banned_phrases: tuple[BannedPhrase, ...] = (
        BannedPhrase(phrase="items in cart", location=PhraseLocation.ANY),
        BannedPhrase(phrase="Read more...", location=PhraseLocation.SUFFIX),
        BannedPhrase(phrase="Sign-in", location=PhraseLocation.PREFIX),
    )
    # substring_line_modifier max_length: only lines with at most this many words are edited.
    # ex) if a line containts more than 10 words, don't remove.
    substring_max_line_words: int = 10

    # ClassVar means Read only
    # because users can simply define their own filter in their filter step.
    # the main purpose of this const is for reference to mirror DCLM
    DCLM_MAX_REMOVED_WORD_RATIO: ClassVar[float] = 0.05


@dataclass(frozen=True)
class UrlFilterConfig:
    """
    DCLM's four url_substring_filter steps (dclm_baseline_refinedweb.yaml steps 1-4,
    mlfoundations/dclm@361714b). The scorer only adds columns; FilterSteps drop documents.

    The three word lists ship with this package. The domain list does not: it is 118 MB.
    """

    # DCLM's refinedweb_banned_domains_curated.txt (4,565,675 lines), one domain per line.
    # Download: https://huggingface.co/datasets/mlfoundations/refinedweb_banned_domains_curated
    # Users use this way: `url_config = UrlFilterConfig(banned_domains_path={s3 path}})`
    banned_domains_path: str

    # soft list uses num_banned_substrs=2: a URL is dropped only
    # when at least 2 distinct soft words match. Strict and hard use the default of 1.
    # ClassVar means Read only
    # because users can simply define their own filter in their filter step.
    # the main purpose of this const is for reference to mirror DCLM
    # Users use `FilterStep("url_soft_words", f"q_url_soft_word_count < {config.DCLM_MIN_SOFT_BANNED_WORDS}"),`
    DCLM_MIN_SOFT_BANNED_WORDS: ClassVar[int] = 2
