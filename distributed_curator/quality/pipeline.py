"""Run quality scorers and filters as one ordered list of steps.

Contract:
- a ScorerStep only adds columns and never drops rows
- a FilterStep only drops rows.
- Filter stats (rows in / rows out per FilterStep) come from
``DataFrame.observe``, so they are collected during the caller's own action
(e.g. the final write) without an extra Spark job.

Example:
    steps = [
        ScorerStep("lid", partial(compute_language_scores, config=ft_config)),
        FilterStep("lang_en", "q_lid_lang = 'en'"),
        ScorerStep("heuristics", compute_heuristic_scores),
        ScorerStep("fasttext", partial(compute_fasttext_quality_scores_jvm, config=ft_config)),
        FilterStep("hq", "q_ft_score > 0.2"),
    ]
    result = run_quality_pipeline(df, steps, collect_filter_stats=True)
    result.df.write.parquet(out)   # the only Spark job
    result.filter_stats()          # [FilterStats(name='lang_en'), ...]; read .rows_in / .rows_out / .kept_ratio
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable

from pyspark.sql import DataFrame, Observation
from pyspark.sql import functions as F

logger = logging.getLogger(__name__)

_ROWS = "rows"


@dataclass(frozen=True)
class ScorerStep:
    """Adds score columns. Must not drop rows."""

    name: str
    fn: Callable[[DataFrame], DataFrame]  # Callable[[input args], return type]


@dataclass(frozen=True)
class FilterStep:
    """Keeps rows matching a Spark SQL boolean expression, e.g. "q_ft_score > 0.2"."""

    name: str
    sql_expr: str


@dataclass(frozen=True)
class FilterStats:
    """Rows in / out of one FilterStep. Read after an action on result.df."""

    name: str
    _rows_in: Observation = field(repr=False)
    _rows_out: Observation = field(repr=False)

    @property
    def rows_in(self) -> int:
        return self._rows_in.get[_ROWS]

    @property
    def rows_out(self) -> int:
        return self._rows_out.get[_ROWS]

    @property
    def kept_ratio(self) -> float:
        return self.rows_out / self.rows_in if self.rows_in else 0.0


@dataclass
class PipelineResult:
    df: DataFrame
    # repr=False: do not show _filter_stats publicly as this is for filter_stats internal.
    _filter_stats: list[FilterStats] = field(default_factory=list, repr=False)

    def filter_stats(self) -> list[FilterStats]:
        """Rows in / out per FilterStep. Blocks until the first action on ``df`` finishes.

        Empty when the pipeline ran with collect_filter_stats=False.

        ex) user code:
            result = run_quality_pipeline(df, steps, collect_filter_stats=True)
            result.df.write.parquet("s3://bucket/curated/")      # Spark job runs here
            for s in result.filter_stats():
                print(f"{s.name:10} {s.rows_in:>12,} -> {s.rows_out:>12,}  kept_ratio {s.kept_ratio:.1%}")
            # lang_en       1,000,000 ->      450,000  kept_ratio 45.0%
            # hq              450,000 ->       45,000  kept_ratio 10.0%
        """
        return list(self._filter_stats)  # numbers are read lazily via each FilterStats' properties


def run_quality_pipeline(
    df: DataFrame,
    steps: list[ScorerStep | FilterStep],
    collect_filter_stats: bool = False,
) -> PipelineResult:
    """Apply steps in order. Lazy: no Spark action runs here; the caller's action
    on ``result.df`` (e.g. a write) runs the whole pipeline as one job.

    collect_filter_stats: attach observe() before/after each FilterStep.
        Off by default so production plans stay plain filters.
    """
    names = [s.name for s in steps]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(f"step names must be unique, got duplicates: {duplicates}")

    observations: list[FilterStats] = []
    step: ScorerStep | FilterStep
    for step in steps:
        if isinstance(step, ScorerStep):
            logger.info(f"quality pipeline: scorer '{step.name}'")
            df = step.fn(df)
        else:
            logger.info(f"quality pipeline: filter '{step.name}': {step.sql_expr}")
            if collect_filter_stats:
                # new Observation per call: an Observation only collects during its first action
                before_obs_obj = Observation(f"{step.name}_in")
                after_obs_obj = Observation(f"{step.name}_out")
                df = df.observe(before_obs_obj, F.count(F.lit(1)).alias(_ROWS))
                df = df.filter(step.sql_expr)
                df = df.observe(after_obs_obj, F.count(F.lit(1)).alias(_ROWS))
                observations.append(FilterStats(step.name, before_obs_obj, after_obs_obj))
            else:
                df = df.filter(step.sql_expr)
    return PipelineResult(df, observations)
