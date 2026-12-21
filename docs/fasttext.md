# fastText models: downloads, sizes, licenses

The quality-scoring module uses two fastText models. **Neither is vendored in
this repository** — both are downloaded by the user and referenced by path
through `FastTextConfig`. Only ~85 KB toy models used by the test suite are
committed (`test/unit_test/fixtures/tiny_*_model.bin`), plus the JVM-converted
copy of the quality toy model (`src/test/resources/fasttext/tiny_quality/`).

## 1. Quality classifier (DCLM OH-2.5 + ELI5)

| | |
|---|---|
| Source | `mlfoundations/fasttext-oh-eli5` on Hugging Face |
| File | `openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train.bin` |
| Size | **2.39 GB** |
| License | **MIT** (per the model card) |
| Labels | `__label__hq` / `__label__cc` |
| Reference threshold | `0.018112` (DCLM's published value; see below) |

This is the classifier used to produce DCLM-Baseline. It scores
"high quality" (OpenHermes 2.5 + Reddit ELI5) against "low quality"
(Common Crawl). `q_ft_score` is the `__label__hq` score exactly as DCLM derives
it from fastText's `predict()`:

- `predict()` returns the top label's `exp(std_log(p)) = p + 1e-5`
  (`std_log` adds 1e-5 to avoid `log(0)`; fastText `src/loss.cc`).
- If the top label is `__label__cc`, the score is `1 - (p_cc + 1e-5)`.

So scores can fall slightly outside [0, 1] (about -1e-5 to 1 + 1e-5). The JVM
scorer reproduces this, since DCLM's 0.018112 threshold was set on these values.

DCLM's own config names the output key `fasttext_oh_eli5_vs_rw_v2_prob`, while
the published `dclm-baseline-1.0` dataset uses the longer
`fasttext_openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train_prob`. Both are
just user-chosen key names for the same score; the pool I/O layer handles the
aliasing.

**The threshold is documented, not applied.** This layer emits scores; the
filter step is separate and user-configured. DCLM applies 0.018112 as a fixed
cutoff, and notes in their repo that computing a *percentile-based* threshold
over the corpus is the more principled approach — which is what
`percentile_filter` provides.

**Training data is not recoverable.** The OH-2.5 + ELI5 corpus used to train
this classifier was never released (open requests on both the HF discussion
and the dclm issue tracker). Users who want a custom classifier must supply
their own positive-class data; see the custom-classifier notes in the
training script.

## 2. Language identification (LID)

Two variants, both from fastText's official language-identification release,
covering **176 languages**, trained on Wikipedia / Tatoeba / SETimes:

| File | Size | Notes |
|---|---|---|
| `lid.176.bin` | ~126 MB (some mirrors report 131 MB) | faster, slightly more accurate |
| `lid.176.ftz` | **~917 KB** | compressed; small accuracy compromise |

License for both: **CC-BY-SA-3.0** (Creative Commons
Attribution-Share-Alike 3.0). Note this is a *share-alike* license, unlike
the MIT-licensed quality classifier — relevant if you redistribute the model
or a derivative. This is one reason neither model is vendored here.

**Prefer `lid.176.ftz` unless you have measured a need for the `.bin`.** At
~917 KB it is three orders of magnitude smaller, which removes LID from the
per-worker memory problem entirely (see below); the accuracy difference is
small for whole-document language ID, which is how this layer uses it.

Models expect UTF-8 input. Labels are ISO-639 codes prefixed with
`__label__`; we strip the prefix and emit `q_lid_lang` / `q_lid_score`.

## Memory: why quality scoring runs on the JVM

A Python scorer loads the model inside a `pandas_udf`, so it lives in the
**Python worker process**. LID still runs this way (see "Known limitation"
below). Spark starts one
worker per concurrent task slot, so the model is duplicated per slot:

| | 2.39 GB quality model | `lid.176.ftz` |
|---|---|---|
| Per executor (4 task slots) | ~9.6 GB | ~3.7 MB |
| Per r6gd.8xlarge node (28 slots) | **~67 GB** | ~26 MB |

The JVM quality scorer memory-maps the converted `.f32` matrices
(`FileChannel.map`, read-only) once per **executor**. Task slots are threads
sharing one address space, so it is one mapping per executor by construction.
The input matrix (~2.31 GB) exceeds Java's ~2 GiB single-mapping limit, so it
is mapped as row-aligned 1 GiB segments.

The mapping is **off-heap**: it does not count against `spark.executor.memory`,
but the pages count toward the executor process's resident memory once touched,
and YARN enforces its container limit on that. Size the ~2.3 GB model into
`spark.executor.memoryOverhead`, not the heap, or YARN may kill the container
under load.

## Python environment caveat

The official `fasttext` package (0.9.3, last released 2022) is **incompatible
with NumPy 2.x**: `model.predict()` raises
`ValueError: Unable to avoid copy while creating an array as requested`.
Training, `save_model`, `labels`, and `get_input_matrix()` are unaffected —
only `predict()`, which is the call this layer depends on.

Options:

1. **Isolated `numpy<2` virtualenv** — what
   `scripts/generate_fasttext_fixtures.py` uses to produce the golden values.
   Keeps the pin out of the repo's environment.
2. **`fasttext-numpy2`** — MIT, a one-line community fork, wheels through
   CPython 3.13. Verified to return bit-identical scores to the official
   package. Convenient for development; deliberately not used to generate the
   correctness fixtures.

The test suite skips the model-dependent tests (with an explicit reason)
when neither is available, so the suite stays green in environments without
a working fasttext.

## Getting the models

```bash
# Quality classifier (2.39 GB, MIT)
huggingface-cli download mlfoundations/fasttext-oh-eli5 \
    openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train.bin --local-dir models/

# Language ID (~917 KB compressed, CC-BY-SA-3.0)
curl -O https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz
```

Convert the quality classifier to JVM artifacts (see "fasttext convert"
below), then point the config at the artifact directory and the LID model:

```python
from distributed_curator.quality import (
    FastTextConfig,
    compute_fasttext_quality_scores_jvm,
    compute_language_scores,
)

config = FastTextConfig(
    quality_artifact_dir="/mnt/models/oh-eli5",  # output of fasttext_convert
    lid_model_path="/mnt/models/lid.176.ftz",
)
df = compute_fasttext_quality_scores_jvm(df, text_column="text", config=config)  # q_ft_score
df = compute_language_scores(df, text_column="text", config=config)  # q_lid_lang, q_lid_score
```

Paths must resolve on **every executor**. Models are not distributed
automatically; cluster-wide distribution (S3 pull to node-local disk) is
part of the production scorer's integration.

# fasttext convert
## Offline model conversion (JVM artifacts)
 
The JVM scorer never parses fastText's binary `.bin` format. It loads a small set
of flat artifacts produced offline by `distributed_curator.quality.fasttext_convert`.
The official `fasttext` Python package is the parser; we never reimplement it.
 
Not every fastText model can be converted — see "Confirmed production models"
below for which of the two models this pipeline currently uses actually
convert, and why one doesn't.
 
### Why a converter exists
 
The `.bin` format is only readable through fastText's own C++ loader. Rather than
port that loader to the JVM, we export the two matrices, the vocabulary, the
labels, and the config the scorer needs into formats the JVM reads directly:
row-major little-endian `float32` for matrices, UTF-8 line-oriented text for
vocab and labels, JSON for config and checksums.
 
### Artifact layout
 
```
<out_dir>/
    manifest.json        format_version, config, matrix shapes, SHA-256 of every file, source .bin hash
    input_matrix.f32     row-major little-endian float32, (n_words + bucket, dim)
    output_matrix.f32    row-major little-endian float32, (n_labels, dim)
    vocab.txt            UTF-8, one word per line, input-matrix row order
    labels.txt           UTF-8, one label per line, output-matrix row order
```
 
The matrix files carry no header. The JVM loader reads shape, dtype, and byte
order from `manifest.json`, then maps each `.f32` file as
`ByteBuffer.order(LITTLE_ENDIAN).asFloatBuffer()`.

#### `format_version`, what is this
Because nothing in these files describes its own layout, the converter and the
loader must agree on it. `manifest.json` carries that agreement as
`format_version` (currently `1`). The loader checks it before reading any other
field and refuses a version it does not know, so a format change fails at load
time instead of producing silently wrong scores.

**Bump the version whenever the converter writes its files differently** (for
example a new column in `vocab.txt`, float16 matrices, or extra Huffman-tree
files for hierarchical softmax). Change both sides together:
`FORMAT_VERSION` in `distributed_curator/quality/fasttext_convert.py` and
`expectedFormatVersion` in `src/main/scala/fasttext/FastTextModelLoader.scala`.
`fasttext_model_loader_test` fails if the two disagree. Artifacts staged in S3
under an older version must then be reconverted.

The per-file SHA-256 values are recorded for provenance but are **not**
re-verified at load time: re-hashing ~2.3 GB on every executor start is not worth
it, and truncated downloads are already caught by the loader's file-size check.
 
Row-order is a hard contract, not a convenience: `vocab.txt` line *i* is
`input_matrix` row *i*, and `labels.txt` line *i* is `output_matrix` row *i*.
Subword and word-n-gram vectors occupy the `bucket` rows appended after the
in-vocabulary words, so `input_matrix` has `n_words + bucket` rows — the
converter asserts this against the loaded model rather than assuming it.
 
### Supported models only
 
The converter reads the model's own training args and **hard-fails** on anything
the JVM scorer cannot represent, so an unsupported model is rejected at
conversion time rather than producing silently wrong scores at scale:
 
- **`loss` must be `softmax`.** With hierarchical softmax the output-matrix rows
  are internal Huffman-tree nodes, not labels, and reconstructing labels would
  require the tree — which a flat matrix does not carry.
- **`model` must be `supervised`.** The scorer performs classification only.
- **Quantized models are rejected.** Convert the unquantized `.bin`.
- **No vocab/label entry may contain a fastText separator byte**
  (space, `\n`, `\t`, `\v`, `\r`, `\f`, `\0`). A line-oriented file cannot
  round-trip one. fastText tokenizes on exactly these bytes, so a real
  vocabulary word can never contain one; the check exists to fail loudly if that
  assumption ever breaks.
### CLI usage
 
```bash
python -m distributed_curator.quality.fasttext_convert \
    /path/to/model.bin \
    /path/to/out_dir
```
 
On success the config block is printed to stdout. Flags:
 
- `--overwrite` — replace `out_dir` if it already exists.
- `--no-verify` — skip the bytewise reload check (not recommended).
By default the CLI runs `verify_export` after writing: it reloads the exported
artifacts and compares them **bytewise** against `get_input_matrix()` /
`get_output_matrix()`, and checks that `vocab.txt` / `labels.txt` reproduce
`get_words()` / `get_labels()` order exactly. Bytewise rather than `==` so `NaN`
and `-0.0` are compared honestly.
 
### Staging to S3
 
Converted **production** artifacts are **not** committed to the repo. They are
derived (regenerable from the `.bin`), multi-GB, and consumed by EMR at runtime
from S3 — the same place the `.bin` models already live. Committing them would
create a second copy that can drift from what the cluster actually loads.

The one exception is the test fixture: the toy quality model converted for the
JVM parity tests (~100 KB). Regenerate it whenever `tiny_quality_model.bin`
changes, together with `fasttext_golden.json`:

```bash
python -m distributed_curator.quality.fasttext_convert \
    test/unit_test/fixtures/tiny_quality_model.bin \
    src/test/resources/fasttext/tiny_quality --overwrite
```
 
The converter writes locally only; upload is a separate documented step:
 
```bash
# Convert locally
python -m distributed_curator.quality.fasttext_convert \
    ./models/oh-eli5.bin \
    ./artifacts/oh-eli5
 
# Stage to S3 alongside the model artifacts
aws s3 cp ./artifacts/oh-eli5 \
    s3://<BUCKET>/<MODEL_PREFIX>/oh-eli5/ \
    --recursive
```
 
`manifest.json` records `source.sha256` — the SHA-256 of the `.bin` it was
converted from. That is the provenance link: a converted artifact set staged in
S3 is always traceable to the exact source model that produced it. If a staged
artifact set is ever in question, compare its manifest `source.sha256` against
the `.bin`.
 
### Confirmed production models
 
Both production `.bin` files were run through the converter and `verify_export`
as the actual acceptance test for the bytewise-reload gate.
 
| model      | dim | n_labels | wordNgrams | bucket    | minn | maxn | loss     | supported |
| ---------- | --- | -------- | ---------- | --------- | ---- | ---- | -------- | --------- |
| oh-eli5    | 100 | 2        | 2          | 2,000,000 | 0    | 0    | softmax  | yes       |
| lid.176    | —   | —        | —          | —         | —    | —    | **hs**   | **no**    |
 
**oh-eli5** — `n_words = 3,777,339`. Converted and verified successfully;
`input_matrix` rows = `n_words + bucket` = 5,777,339, confirming the row-count
contract against a real (not stub) model. `minn = maxn = 0`: no character-level
subwords. `wordNgrams = 2` means it does hash word *bigrams* into the `bucket`
range — a different mechanism from character subwords — so PR-7 needs whole-word
and whole-bigram lookups, not character-level hashing.
 
**lid.176** — `read_model_config` rejected it: `loss = hs` (hierarchical
softmax), not `softmax`. This is exactly the check working as designed — see
"Supported models only" above. `lid.176` was trained with hierarchical softmax
regardless of its label count being small; label count alone doesn't predict
loss type, which is why the converter checks the model rather than assuming
from context. No dim/bucket/minn/maxn values were read since conversion stops
at the loss check before those matter.
 
> **PR-7 sizing note (resolved):** the JVM scorer, as scoped, only needs to
> support **oh-eli5** — the only model that converts today. It needs whole-word
> and whole-bigram lookups only; **no subword/character hashing is required.**
> `lid.176` is out of scope for the current quality-scoring work: language ID
> is deferred to Phase 2 per the project's own phase-gated plan, and hierarchical
> softmax support (Huffman-tree export format + JVM tree-walking inference) is
> real, separate scope that should be sized when Phase 2 actually starts —
> not added speculatively here for a model nothing currently calls.
 
### Known limitation: hierarchical-softmax models are rejected by design
 
Not every fastText model can be converted today. Models trained with
hierarchical softmax (`loss = hs`) are rejected at conversion time with a clear
`UnsupportedModelError` rather than producing a matrix that looks valid but
scores nonsense (see "Supported models only" above for why). `lid.176`, the
standard fastText language-identification model, is one such model.
 
Supporting hierarchical softmax would require:
1. Exporting the Huffman tree structure itself (parent/child pointers per
   internal node, and which leaf maps to which label) — nothing in the current
   flat-matrix format carries this.
2. JVM tree-walking inference in PR-7's scorer, replacing the single
   matvec-and-softmax path with a root-to-leaf traversal.
This is real, scoped work, not a small extension — appropriately deferred
alongside the rest of Phase 2 language-ID work rather than folded into PR-6.
 
### Memory footprint
 
`get_input_matrix()` returns a copy, so conversion transiently holds the loaded
model plus a full `float32` copy of the input matrix — budget roughly 2× the
model size. Matrix writing is chunked, so nothing beyond that copy is allocated
during export. `verify_export` loads the model a second time (sequentially, not
concurrently with the first). For the ~2.39 GB production models this is
comfortable on the conversion box; it is not intended to run on the EMR
executors.

## Optimization

### Dictionary.scala

flame graph identified that `addToken()` is one of slowest functions.
This takes 3 loop passes:
- hashCode (inside of `word2Id.getIfAbsent` to look up a key)
- equal check
- fnv1a

```scala
val token = java.util.Arrays.copyOfRange(bytes, start, end)
val id    = word2Id.getIfAbsent(new ByteKey(token), -1)
wordHashes.add(FastTextDictionary.fnv1aHash(token))
```

```mermaid
flowchart LR
  subgraph Current["Current: 2 allocations per token"]
    direction LR
    A1["slice<br/><small>in doc</small>"] --> A2["byte[]<br/><small>alloc 1</small>"] --> A3["ByteKey<br/><small>alloc 2</small>"]
  end
  subgraph Proposed["Proposed: 0 allocations per token"]
    direction LR
    B1["slice<br/><small>no copy</small>"] --> B2["ByteVocab.get<br/><small>compares in place</small>"]
  end

  classDef cur fill:#FAECE7,stroke:#993C1D,color:#712B13
  classDef new fill:#E1F5EE,stroke:#0F6E56,color:#085041
  classDef neutral fill:#F1EFE8,stroke:#5F5E5A,color:#444441
  class A2,A3 cur
  class B2 new
  class A1,B1 neutral
```

### 2. Passes over the token bytes

```mermaid
flowchart TB
  subgraph Current["Current: 3 passes over the same bytes"]
    direction TB
    C0["token bytes"] --> C1["hashCode"]
    C0 --> C2["equals"]
    C0 --> C3["fnv1a"]
  end
  subgraph Proposed["Proposed: in vocab 2 passes, out of vocab usually 1"]
    direction TB
    P0["token bytes"] --> P1["fnv1a → h"]
    P1 --> P2["ByteVocab.get<br/><small>+1 compare on hit</small>"]
    P1 --> P3["bigram hash<br/><small>reuses h</small>"]
  end

  classDef cur fill:#FAECE7,stroke:#993C1D,color:#712B13
  classDef new fill:#E1F5EE,stroke:#0F6E56,color:#085041
  classDef neutral fill:#F1EFE8,stroke:#5F5E5A,color:#444441
  class C1,C2,C3 cur
  class P1,P2,P3 new
  class C0,P0 neutral
```

| Token kind | Current | Proposed |
|---|---|---|
| In vocab (most tokens) | 3 passes + 2 allocations | 2 passes (hash + one in-place compare), 0 allocations |
| Out of vocab | 3 passes + 2 allocations | Usually 1 pass, 0 allocations |
### 3. String round trip in `score` (PR #87)

The JFR flame graph showed `String.getBytes` at ~11% of samples, directly under
`FastTextScorer.score`. Spark already holds the text as UTF-8 bytes, but the UDF
decoded it to a `String`, normalized the `String`, then encoded it back to bytes
for the dictionary.

| Before | After |
|---|---|
| `UTF8String` → `String` → `TextNormalizer.normalize` → `getBytes(UTF_8)` → `collectInputIds` | `col.cast("binary")` → `TextNormalizer.normalizeBytes` → `collectInputIds` |

`normalizeBytes` reproduces Python's `" ".join(text.strip().splitlines())` on
UTF-8 bytes directly. Normalize plus byte conversion went from ~12.8% to ~5.4% of
samples. Output is identical (458,922 kept at 100 WET, before and after).

### 4. Per-row path resolution in `qualityScorer` (PR #88)

The next profile showed `FastTextScorerWrapper.qualityScorer` → `Paths.get` →
`UnixPath.normalizeAndCheck` almost as wide as `score` itself: the model directory
was parsed, made absolute and normalized for every row, and a `ScorerPerExecutor`
holder was allocated per row before `compareAndSet`.

Now the driver normalizes `quality_artifact_dir` once (and rejects relative
paths), and the executor only compares that string; the holder is allocated only
while the pointer is empty.

### End-to-end effect

PRs #87 and #88 each removed their hot spot from the profile, but the 100 WET
fastText-only wall time stayed at ~104 s: scoring is only ~20% of task CPU, and at
that scale the wall time is set by ~90 large row-group tasks. See
[quality_benchmark.md](quality_benchmark.md#4-where-the-time-goes).
