# Quality pipeline benchmark (EMR)

Results of `spark_quality_test.py` (in `distributed-curator-infra`) on EMR 7.12.0
(Spark 3.5.6, Scala 2.12, Corretto 17). Input is the cached
`common_crawl_df_filtered` Parquet for each scale. Output goes to the `noop`
writer, so the numbers measure scoring and filtering only, not writing.

Three pipelines are measured:

- **fastText only**: `compute_fasttext_quality_scores_jvm` → `q_ft_score > 0.2`
- **Heuristics + fastText**: heuristics (Cython `pandas_udf`) → `has_words >= 50` → fastText (JVM) → `q_ft_score > 0.2`
- **LID + heuristics + fastText**: language ID (`lid.176.bin`, Python `pandas_udf`) → `english`
  (`q_lid_lang = 'en' AND q_lid_score >= 0.65`) → heuristics → `has_words >= 50`
  → fastText (JVM) → `q_ft_score > 0.2`

"Heuristics" here means the heuristics scorer, which computes all 21
`q_heur_*` columns (word count, repetition, stop words, and others). Only one of
them is used as a filter: `has_words` (`q_heur_word_count >= 50`). None of these
pipelines is DCLM's full recipe.

> **Correction.** The first two pipelines have no language filter. Their 15.8%
> fastText pass rate (section 2) is mostly **non-English** documents: once LID
> keeps only English, 0.6% pass the same `0.2` threshold. `0.2` is also not
> DCLM's threshold: DCLM keeps the top 10%, with reference threshold `0.018112`
> (section 2.1). The time and throughput numbers are unaffected.

## 1. Summary

| Scale | Cluster | Pipeline | Docs | Time | Docs/sec | Docs/sec/core |
|---|---|---|---|---|---|---|
| 100 WET | 4× r6gd.2xlarge, 32 cores | fastText only | 2,926,920 | ~104 s | ~28,000 | ~874 |
| 100 WET | 4× r6gd.2xlarge, 32 cores | Heuristics + fastText | 2,926,920 | 179 s ¹ | ~16,350 | 510 |
| 1K WET | 2× r6gd.8xlarge, 64 cores | fastText only | 29,250,980 | 414 s | 70,652 | 1,104 |
| 1K WET | 2× r6gd.8xlarge, 64 cores | Heuristics + fastText | 29,250,980 | 591 s ² | 49,511 | 774 |
| 1K WET | 2× r6gd.8xlarge, 64 cores | LID + heuristics + fastText | 29,250,980 | 768.75 s | 38,050 | 594.5 |

¹ Measured before the fastText optimizations in section 4 (PRs #85, #87, #88).
² Spark SQL query duration from the history server REST API (`/sql`); the
script's own printout was lost with the client connection.

LID adds 30% to the heuristics + fastText pipeline's time (591 s → 768.75 s), even though it
removes two thirds of the documents before the heuristics and fastText run.

10× the data on 2× the cores took about 4× the time (fastText only: 104 s → 414 s).
Throughput per core went **up** at 1K, so the pipeline scales at least linearly.

## 2. Filter stats (funnel)

From the Spark SQL `Filter` nodes ("number of output rows") of the 1K heuristics + fastText run:

| Step | Rows out | Kept | 100 WET |
|---|---|---|---|
| Scan | 29,250,980 | — | 2,926,920 |
| `has_words >= 50` | 28,323,486 | 96.83% | 96.8% |
| `q_ft_score > 0.2` | 4,474,673 | 15.80% | 15.8% |
| Overall | | 15.30% | |

The ratios match across a 10× scale change. fastText only (no heuristics filter)
keeps 15.7% at both scales (458,922 at 100 WET, 4,587,441 at 1K). As the
correction above says, most of these documents are not English.

1K LID + heuristics + fastText run:

| Step | Kept (of previous step) |
|---|---|
| `english` (LID `en`, score ≥ 0.65) | 33.6% |
| `has_words >= 50` | 97.2% |
| `q_ft_score > 0.2` | 0.6% (54,110 documents) |

### 2.1 Threshold: `0.2` vs DCLM's `0.018112`

On 1 WET file with the same steps and DCLM's threshold `0.018112`:

| Step | Kept (of previous step) |
|---|---|
| `english` | 33.5% |
| `has_words >= 50` | 97.5% |
| `q_ft_score > 0.018112` | 2.1% (198 of 9,488) |

DCLM keeps about 10% at this threshold. The gap is not the scorer (section 5
shows exact parity); it is the input. This pipeline applies only one of DCLM's
heuristic filters before fastText, and none of its URL filters or line-level
cleanup, so pages that DCLM would drop earlier reach fastText here.

## 3. Cluster configuration

### 100 WET

```bash
--num-executors 8 --executor-cores 4 --executor-memory 12g
--conf spark.executor.memoryOverhead=5g
```

### 1K WET

Executors are sized by cores first (64 cores / 4 = 16 executors, 8 per node), then
memory per node: YARN gives about 236 GiB per r6gd.8xlarge, so
(236 − 8 × 7) / 8 ≈ 22 GiB heap.

```bash
spark-submit \
  --master yarn --deploy-mode client \
  --num-executors 16 --executor-cores 4 --executor-memory 22g \
  --conf spark.executor.memoryOverhead=7g \
  --conf spark.sql.execution.arrow.maxRecordsPerBatch=35000 \
  ...
  spark_quality_test.py production_proof
```

`--deploy-mode client` keeps the driver on the primary node, so all 64 core-node
cores go to executors.

### Memory per executor (peak `peakMemoryMetrics`)

| Run | JVM process | Python workers | Total | Container |
|---|---|---|---|---|
| 1K, fastText only | 10.9 GB | 0 (no Python worker) | 10.9 GB | 29 GiB |
| 1K, heuristics + fastText | 14.1 GB | 3.6 GB (4 workers) | 17.8 GB (~57%) | 29 GiB |
| 1K, LID + heuristics + fastText | 9.4 GB | 7.2 GB | 16.6 GB (~53%) | 29 GiB |

The heap is mostly unused: peak heap at 100 WET was 4.4 GB. The fastText model
(~2.3 GB) is memory-mapped off-heap and counted in the JVM process memory, not the
heap. Python worker memory comes from the heuristics `pandas_udf`; it grows with
`maxRecordsPerBatch`.

## 4. Where the time goes

100 WET, fastText only, from the history server (`/api/v1/applications/<id>/stages`):

| Metric | Value |
|---|---|
| Task run time, all tasks | 2,737 s |
| Task CPU time, all tasks | 2,055 s (75%) |
| Run time ÷ 32 cores | ~86 s (wall time was ~104 s) |

- **Partitioning.** `spark.default.parallelism=1000` gives 1,001 tasks, but only
  tasks that contain a Parquet row group (~128 MiB, ~32,000 docs) read data. At
  100 WET that is ~90 real tasks of ~40 s on 32 cores, so the last round is only
  partly full (~18 s of the ~104 s). At 1K every one of the 1,085 tasks reads data
  (median 127 MiB), so this effect is small.
- **CPU per document.** ~0.7 ms of task CPU per document at 100 WET; fastText
  scoring (`FastTextScorer.score`) is only ~18–20% of the profile. The rest is
  Parquet decoding, Spark row handling and the UDF call path.
- **Per-core speed at 1K.** Median task time dropped from ~40 s (100 WET) to 26 s
  (1K) for the same ~32,000 docs. The likely cause is network: r6gd.8xlarge
  sustains more bandwidth than r6gd.2xlarge for reading from S3.

See [fasttext.md](fasttext.md#optimization) for the profiling-driven
optimizations of the scorer itself.

### 4.1 Language ID

1K LID + heuristics + fastText run, stage 1 (the scoring stage):

| Metric | Value |
|---|---|
| Task run time, all tasks | 46,971 s |
| JVM task CPU time | 6,963 s (14.8%) |
| Run time per input document | 1.61 ms |
| Tasks | 2,004 |

JVM CPU time is low because it counts only the JVM task thread. The LID and
heuristics `pandas_udf`s run in Python worker processes, whose CPU time is not
included. About half of the 2,004 tasks read no data: `spark.default.parallelism`
is 2000 in the cluster's `spark-defaults`, more than the number of Parquet row
groups. Empty tasks finish in milliseconds, so the cost is negligible.

A Python profile (`spark.python.profile=true`) of the LID UDF on 1 WET file:

| Function | Self time | Share |
|---|---|---|
| `score_language` (fastText C++ `predict`) | 25.63 s | 97.5% |
| `normalize_text` | 0.36 s | 1.4% |

That is about 0.88 ms per document in the C++ `predict` call itself, so moving
the Python wrapper to the JVM would save little. The LID step stays a Python
`pandas_udf`.

## 5. Parity with DCLM-Baseline

DCLM-Baseline stores DCLM's own fastText score for every document
(`fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob`). We scored
5,000 documents from one shard
(`global-shard_01_of_10/local-shard_0_of_10/shard_00000000_processed.jsonl.zstd`)
with `compute_fasttext_quality_scores_jvm` and compared:

| Metric | Value |
|---|---|
| Mean absolute difference | 1.36 × 10⁻⁸ |
| Max absolute difference | 4.60 × 10⁻⁸ |
| Pass rate at `0.018112` | 100% |

Differences of 10⁻⁸ are float32 rounding: the JVM scorer gives the same score as
DCLM's pipeline on real web text. Every DCLM-Baseline document passes the
threshold, as expected for a dataset that DCLM built with it.

## 6. How to read these numbers from the Spark history server

`executorCpuTime` is not shown in the Spark UI; it is in the REST API.

```bash
APP=<application id>

# Stage totals: run time vs CPU time
curl -s "http://localhost:18080/api/v1/applications/$APP/stages" \
  | python3 -c "import json,sys; [print(s['stageId'], s['numTasks'], 'run_s=', s['executorRunTime']/1000, 'cpu_s=', s['executorCpuTime']/1e9) for s in json.load(sys.stdin)]"

# Funnel: rows out of each Filter node
curl -s "http://localhost:18080/api/v1/applications/$APP/sql?details=true" \
  | python3 -c "
import json,sys
for q in json.load(sys.stdin):
    for n in q['nodes']:
        for m in n.get('metrics', []):
            if m['name'] == 'number of output rows':
                print(q['id'], n['nodeName'], m['value'])"

# Processing time: SQL query duration
curl -s "http://localhost:18080/api/v1/applications/$APP/sql" \
  | python3 -c "import json,sys; [print(q['id'], round(q['duration']/1000, 1), 's') for q in json.load(sys.stdin)]"

# Peak memory per executor (ProcessTreeJVMRSSMemory, ProcessTreePythonRSSMemory)
curl -s "http://localhost:18080/api/v1/applications/$APP/allexecutors"
```
