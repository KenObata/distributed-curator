# Quality pipeline User Guide


## 1.User side code
`run_quality_pipeline()` runs quality scorers and filters as **one ordered list of steps**.
There is no mode flag: the step list *is* the recipe.

```python
from distributed_curator.quality.pipeline import FilterStep, ScorerStep, run_quality_pipeline

result = run_quality_pipeline(df, steps, collect_filter_stats=True)  # lazy, no Spark job yet
result.df.write.parquet("s3://bucket/curated/")                       # the only Spark job
result.filter_stats()                                                 # rows in / out per filter
```

## 2.Explanation of Each Step 

There are 2 types of operaiton in step. Either ScorerStep of FilterStep.
| Step | What it does | Contract |
|---|---|---|
| `ScorerStep(name, fn)` | `fn(df) -> df` adds score columns | never drops rows |
| `FilterStep(name, sql_expr)` | keeps rows where the Spark SQL expression is true | only drops rows |

Step names must be unique. A typo in a `FilterStep` column name fails immediately at
`run_quality_pipeline()` (Spark analyzes the filter eagerly and lists the available columns),
not at the final write.

### 2-1.ScorerStep | Score columns

Filters are written against these columns, so this is the list to look at before writing a `FilterStep`.

### `compute_url_filter` (DCLM URL filters)

Scores each document by its **URL** against DCLM-Baseline's four ban lists (adult, spam and other
blocklisted sites). It runs in Spark SQL only (no Python UDF) and reads only the `url` column,
so it is the cheapest step: put it first, before LID. Parity is tested against DCLM's own
`url_substring_filter`.

| Column | Type | Meaning |
|---|---|---|
| `q_url_banned_domain` | boolean | the URL's host is in the domain list |
| `q_url_strict_word_count` | int | distinct strict-list words found anywhere in the URL, after removing `-` and `.` |
| `q_url_hard_word_count` | int | distinct hard-list words found as whole words |
| `q_url_soft_word_count` | int | distinct soft-list words found as whole words |

A `NULL` URL scores as not banned (`false` and `0`s). All matching is case-insensitive.

The three word lists ship with the package. The domain list (4.6M domains, 118 MB) does not:
download it once and point the config at it (a local or S3 path; it is read as text):

```bash
curl -L -o refinedweb_banned_domains_curated.txt \
  https://huggingface.co/datasets/mlfoundations/refinedweb_banned_domains_curated/resolve/main/refinedweb_banned_domains_curated.txt
```

```python
from distributed_curator.quality import UrlFilterConfig, compute_url_filter

url_config = UrlFilterConfig(banned_domains_path="s3://my-bucket/banlists/refinedweb_banned_domains_curated.txt")
steps = [
    ScorerStep("url_filter", partial(compute_url_filter, config=url_config)),
    FilterStep("url_banned_domain", "NOT q_url_banned_domain"),
    FilterStep("url_strict_words", "q_url_strict_word_count = 0"),
    FilterStep("url_hard_words", "q_url_hard_word_count = 0"),
    FilterStep("url_soft_words", f"q_url_soft_word_count < {UrlFilterConfig.DCLM_MIN_SOFT_BANNED_WORDS}"),
    ...  # LID and the rest
]
```

These four FilterSteps are DCLM's thresholds: one strict or hard word drops a URL, soft words
need two different ones. Pass `url_column=` if your URL column has another name.

**Memory:** the domain list is broadcast, so the driver builds it once (about 1 GB extra heap)
and each executor holds one copy (a few hundred MB). Give the driver at least 8 GB
(`--driver-memory 8g`); `spark.sql.autoBroadcastJoinThreshold` does not need changing.

### `compute_url_removal` (DCLM URL removal)

Deletes URLs and IPv4 addresses (dotted-quad addresses such as `192.168.1.10`) from the **text**,
as DCLM-Baseline does right after its URL filters. It runs in Spark SQL only (no Python UDF), and
parity is tested against DCLM's own `url_removal_modifier`.

| Column | Type | Meaning |
|---|---|---|
| `text_no_url` | string | the text with URLs and IPv4 addresses removed; `NULL` when text is `NULL` |

The input `text` column is kept unchanged. DCLM's behavior is reproduced exactly, including a quirk:
URL removal only runs when the text **starts with** a TLD (top-level domain, such as `com` or `th`),
because DCLM checks with `re.match`. So `The docs at example.com` loses the URL, but
`Hello, the docs at example.com` keeps it. IPv4 addresses are always removed. Matching is case-sensitive
(`EXAMPLE.COM` is kept), and up to 10 whitespace characters before each URL are removed with it.

**How to use it in a pipeline:**

1. **Order:** after the URL filters, before LID (as in DCLM).
2. **Drop documents left empty**, as DCLM does: `FilterStep("url_removal_not_empty", "text_no_url <> ''")`.
3. **Score the cleaned text downstream:** pass `text_column="text_no_url"` to `compute_language_scores`,
   `compute_heuristic_scores` and `compute_line_cleanup`.

No extra packages or model files are needed: the IANA TLD list ships with the package.

#### Why the URL step runs as a Scala UDF

Spark's built-in regex for URL removal is being replaced by a Scala UDF (user-defined function).
This note explains why.

DCLM's URL regex has this shape, with 1,591 TLDs (top-level domains):

```
\s{0,10}(scheme)?[-a-zA-Z0-9@:%._\+~#=]{1,256}\.(TLD)\b(path)
```

We measured the cost on DCLM-Pool `validation` (370,754 documents reach this step, 32 executor cores,
input cached). With the TLDs as a flat list, URL removal cost 5.8 core-ms per document. With the TLDs
as a trie, it costs 2.5 core-ms per document. The pipeline takes 79.74 s with URL removal and 50.59 s
without it, so the step is still about 37% of the whole pipeline. The trie only made the part **after**
the dot cheap. The part before the dot is what remains.

| Option | Where it runs | Main cost |
|---|---|---|
| Spark's built-in regex | JVM (Java Virtual Machine) | re-reads up to 256 characters from every position |
| Python UDF (pandas UDF with Arrow) | Python worker | copies every text to Python and back, plus a slow character loop |
| **Scala UDF (chosen)** | JVM | one cheap comparison per character |

**Spark's built-in regex.** `regexp_replace` needs no Python, but a regex must try a match from every start
position. At each character, `{1,256}` reads up to 256 characters ahead, backs off looking for a dot, and
fails. The next position reads almost the same characters again. Java's regex engine is a backtracking
engine and keeps no memory between positions. The one required character, the dot, is in the middle of the
pattern, so the engine can't jump to it.

**Python UDF.** This would run our own scan in Python. It has two costs:

- **Transfer:** every text goes from the JVM through Arrow to Python, and the cleaned text comes back. This
  step runs before LID (language identification), so that is 100% of the documents that reach it.
- **A slow loop:** on every step, the interpreter reads and dispatches each bytecode instruction, checks types
  at run time (what `+` means for these objects), and repeats bounds and safety checks. Values are also boxed
  as Python objects with reference counting: a new 1-character string per letter, and new int objects.

Cython would fix the slow loop but not the transfer.

**Scala UDF.** It runs inside the executor JVM, so there is no transfer, and JIT (just-in-time) compilation
turns the loop into machine code. It still looks at the text character by character, but only to find dots.
Only at a dot does it check the TLD trie, then walk left (at most 256 URL characters, the optional scheme, and
at most 10 whitespace characters) and right (the path). So it never re-reads up to 256 characters from every
position. The gain comes from this algorithm, which a regex cannot express. The JVM is where it can run
without paying for the Python transfer.

**Correctness.** The output must equal DCLM's exactly. The Scala UDF will be checked by the golden fixture, a fuzz
comparison against DCLM's code, the retrie pattern test, and a test that the scan equals the original Spark
regex on generated texts. The regex is kept only as a private reference in the tests, not as an option.

Faster non-backtracking regex engines exist (Google's RE2, Rust's regex), but Spark's built-in functions use
Java's regex, so they aren't an option here.

### `compute_language_scores` (fastText LID, `lid.176`)

| Column | Type | Meaning |
|---|---|---|
| `q_lid_lang` | string | top language code, e.g. `en`, `ja` |
| `q_lid_score` | double | confidence of that language, 0–1 |

### `compute_fasttext_quality_scores_jvm` (DCLM fastText quality, JVM scorer)

| Column | Type | Meaning |
|---|---|---|
| `q_ft_score` | double | probability the doc is high quality, 0–1; `NULL` when text is `NULL` |

`quality_artifact_dir` must be an **absolute local path** that exists on every executor:

```python
from distributed_curator.quality.config import FastTextConfig

ft_config = FastTextConfig(
    quality_artifact_dir="/mnt/models/oh-eli5",   # absolute; output of fasttext_convert
    lid_model_path="/mnt/models/lid.176.ftz",     # used by compute_language_scores
)
```

A relative path such as `models/oh-eli5` raises `ValueError` when the scorer is called, because
the driver and executors have different working directories. An `s3://` URI is rejected too:
copy the model to local disk on every node first. See [fasttext.md](fasttext.md) for download and conversion.

### `compute_heuristic_scores` (Gopher-style rules)

Groups are switched on/off by `HeuristicConfig` flags. The n-gram group needs
`implementation="kernel"` (compiled Cython extension); `"native"` omits it.

| Column | Type | Meaning |
|---|---|---|
| `q_heur_word_count` | int | words, excluding symbol-only tokens |
| `q_heur_mean_word_len` | double | mean word length in chars |
| `q_heur_hash_word_ratio`, `q_heur_ellipsis_word_ratio` | double | `#` / ellipsis tokens per word |
| `q_heur_bullet_line_frac`, `q_heur_ellipsis_line_frac` | double | lines starting with a bullet / ending with an ellipsis |
| `q_heur_alpha_word_frac` | double | words containing at least one letter |
| `q_heur_stopword_count` | int | English stop words |
| `q_heur_dup_line_frac`, `q_heur_dup_line_char_frac` | double | duplicated lines, by count / by chars |
| `q_heur_dup_para_frac`, `q_heur_dup_para_char_frac` | double | duplicated paragraphs, by count / by chars |
| `q_heur_top_ngram_char_frac_{2,3,4}` | double | chars in the most frequent n-gram (kernel only) |
| `q_heur_dup_ngram_char_frac_{5..10}` | double | chars in duplicated n-grams (kernel only) |

### `compute_line_cleanup` (DCLM line-level cleanup)

Removes boilerplate **lines** from each document: menus, buttons and counters such as
`HOME`, `Sign-in`, `3 likes`, `Read more...`. It is a port of DCLM-Baseline's line modifiers,
with parity tested against DCLM's own code. Unlike the other scorers, it produces a new text
column, and the document-level decision is a separate `FilterStep`.

| Column | Type | Meaning |
|---|---|---|
| `text_clean` | string | the text with boilerplate lines removed; `NULL` when text is `NULL` |
| `q_line_removed_word_frac` | double | words removed / words before, 0–1; `1.0` when nothing is left; `NULL` when text is `NULL` |

The input `text` column is kept unchanged. Rules, applied in this order:

| Rule | Removes a line if… | `LineCleanupConfig` field |
|---|---|---|
| uppercase | uppercase characters / line length > 0.5 | `max_uppercase_line_ratio` |
| numeric | the line is all digits | `max_numeric_line_ratio` |
| counter | it looks like `3 likes` or `1.2K views` | `remove_counter_lines` |
| line length | it has fewer than 2 words (empty lines are kept) | `min_line_words` |
| substrings | lines of ≤ 10 words lose `items in cart`, a trailing `Read more...` and a leading `Sign-in`; a line with nothing else left is removed | `banned_phrases`, `substring_max_line_words` |

The defaults reproduce DCLM. Pass a config to change them:

```python
from distributed_curator.quality import LineCleanupConfig, compute_line_cleanup

cleanup_config = LineCleanupConfig(min_line_words=1)   # e.g. keep one-word lines
ScorerStep("line_cleanup", partial(compute_line_cleanup, config=cleanup_config))
```

**How to use it in a pipeline:**

1. **Order:** after the document-level heuristic filters, before fastText (as in DCLM).
   The heuristics score the original text; fastText scores the cleaned text.
2. **Drop documents that lost too much:** DCLM drops a document if the cleanup removed more
   than 5% of its words:
   `FilterStep("word_removal_ratio", f"q_line_removed_word_frac <= {LineCleanupConfig.DCLM_MAX_REMOVED_WORD_RATIO}")`
3. **Score the cleaned text with fastText:** pass `text_column="text_clean"` to
   `compute_fasttext_quality_scores_jvm`. Without it, fastText scores the original `text` and
   the cleanup has no effect on the quality score.

No extra packages or model files are needed.

## 2-2. Filter Step | Filter stats

`collect_filter_stats=True` attaches `DataFrame.observe()` row counters before and after each
`FilterStep`. They are filled in during your own action (the write), so **no extra Spark job**.
Off by default, so production plans stay plain filters.

```python
result = run_quality_pipeline(df, steps, collect_filter_stats=True)
result.df.write.parquet("s3://bucket/curated/")
for s in result.filter_stats():
    print(f"{s.name:10} {s.rows_in:>12,} -> {s.rows_out:>12,}  kept_ratio {s.kept_ratio:.1%}")
```

```
lang_en       1,000,000 ->      450,000  kept_ratio 45.0%
gopher_len      450,000 ->      300,000  kept_ratio 66.7%
hq              300,000 ->       45,000  kept_ratio 15.0%
```

Read it as a funnel: each filter's `rows_in` is the previous filter's `rows_out`
(scorers never drop rows). Share of the original input kept: `s.rows_out / stats[0].rows_in`.

Rules:

- Read `filter_stats()` **after** an action on `result.df`; before that, reading a count blocks.
- Counts come from the **first** action only. Call `run_quality_pipeline()` again for a fresh run.
- Empty list when `collect_filter_stats=False`.

## 3.For users: more options to write user code

In general, quality filtering on large corpus has 2 ways to fetch data.
One approach is filter data early (section 3-2). 
Another approach is score against all docs first, then don't filter at all (section 3-1).
This library supports both. It is flexible that users can define the order of steps on their own.

### 3-1.Analysis mode: score everything, filter nothing

Use it to look at score distributions before choosing thresholds. Every row is kept.

```python
steps = [
    ScorerStep("lid", partial(compute_language_scores, config=ft_config)),
    ScorerStep("heuristics", partial(compute_heuristic_scores, implementation="kernel")),
    ScorerStep("fasttext", partial(compute_fasttext_quality_scores_jvm, config=ft_config)),
]
scored = run_quality_pipeline(df, steps).df
```

### 3-2. DCLM-style cascade: filter early

Cheap filters first, so expensive scorers only see surviving rows
(the URL filters read only the URL, so LID never sees blocklisted sites; fastText below scores English rows only).

```python
from distributed_curator.quality import UrlFilterConfig, compute_url_filter

url_config = UrlFilterConfig(banned_domains_path="s3://my-bucket/banlists/refinedweb_banned_domains_curated.txt")
steps = [
    ScorerStep("url_filter", partial(compute_url_filter, config=url_config)),
    FilterStep("url_banned_domain", "NOT q_url_banned_domain"),
    FilterStep("url_strict_words", "q_url_strict_word_count = 0"),
    FilterStep("url_hard_words", "q_url_hard_word_count = 0"),
    FilterStep("url_soft_words", f"q_url_soft_word_count < {UrlFilterConfig.DCLM_MIN_SOFT_BANNED_WORDS}"),
    ScorerStep("lid", partial(compute_language_scores, config=ft_config)),
    FilterStep("lang_en", "q_lid_lang = 'en' AND q_lid_score >= 0.65"),
    ScorerStep("heuristics", partial(compute_heuristic_scores, implementation="kernel")),
    FilterStep("gopher_len", "q_heur_word_count BETWEEN 50 AND 100000 AND q_heur_mean_word_len BETWEEN 3 AND 10"),
    ScorerStep("line_cleanup", compute_line_cleanup),
    FilterStep("word_removal_ratio", f"q_line_removed_word_frac <= {LineCleanupConfig.DCLM_MAX_REMOVED_WORD_RATIO}"),
    ScorerStep("fasttext", partial(compute_fasttext_quality_scores_jvm, text_column="text_clean", config=ft_config)),
    FilterStep("hq", f"q_ft_score > {FastTextConfig.DCLM_REFERENCE_THRESHOLD}"),
]
```

The URL filters, the line cleanup and the three DCLM constants follow DCLM-Baseline. `gopher_len` shows only two
of DCLM's heuristic filters; the others are written the same way. Thresholds are starting
points; tune them on your own data with filter stats.

### Percentile caveat

A cutoff like "keep the top 10% by `q_ft_score`" depends on **which rows it is computed over**.
In the cascade, fastText only sees rows that passed the earlier filters, so the top 10% *after*
`lang_en` and `gopher_len` is a different (higher) cutoff than the top 10% of the raw crawl.
State the population whenever you quote a percentile, and compute it at the same point in
the step list where the filter will run.