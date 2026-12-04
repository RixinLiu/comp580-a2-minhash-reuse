---
title: "Assignment 2: MinHash for Efficient Agent Trajectories"
author: "Rixin Liu (rl165) — COMP 480/580, Fall 2026"
---

Code: <https://github.com/RixinLiu/comp580-a2-minhash-reuse>

**Result.** On 420 tasks from eight datasets, task-level reuse answered 150 tasks without the
agent, none of them wrongly, and cut input tokens by 31 %, model requests by 33 % and time by 38 %,
with accuracy at 94.8 % against the baseline's 93.3 %. Content-level reuse is exact and removes
32-56 % of the characters when a scenario's files are read one after another, but in the agent
runs it changed input tokens by 2 % and lowered the pass rate on `revisions`.

# 1. Setup

Datasets: `tickets`, `bugs`, `docs`, `citations`, `hosts`, `configs`, `code`, `revisions` (420
incoming tasks). All configurations use the unmodified Spartacus harness with
`gemini-3.5-flash-lite`, the same prompt ("Read INSTRUCTIONS.md and follow it: solve the task in
task.json and write answer.json."), the same tools and a limit of 40 turns. Each task runs in its
own directory with the dataset's `env/` files, the task and, for corpus datasets, the files of its
scenario. `baseline` is the agent alone; `task` asks `policy.py` first; `content` passes the
output of `read_file`, `bash` and `grep` through `content.py`; `both` does both. Tasks arrive in
`seq` order and an agent answer is indexed only after `verify.py` passes it. Each configuration was
run once, with the model served by Vertex AI (`vertex.py`).

# 2. Method

**MinHash and LSH (`minhash.py`).** Text is lower-cased and split into alphanumeric words; a
shingle is three consecutive words, hashed to 64 bits with BLAKE2b. The 128 hash functions are
$h_i(x) = (a_i x + b_i) \bmod (2^{61}-1)$ with a fixed seed; a signature holds the 128 minima, and
the fraction of equal components estimates the Jaccard similarity. The LSH index stores each
signature under $b$ bands of $r$ rows; two items are candidates when one band is equal.

**Task-level reuse (`policy.py`).** A verified answer is reused only if a record passes four tests:

1. *Retrieval*: it is an LSH candidate ($b=64$, $r=2$: found with probability 0.93 at $J=0.2$).
2. *Validation*: the fields that `INSTRUCTIONS.md` lists under "Validation" are equal after
   normalisation (for example product, error code and platform for `tickets`; scenario, kind and
   target for the corpus datasets).
3. *Similarity*: the exact Jaccard similarity of the shingle sets reaches a threshold.
4. *Agreement*: all records that pass tests 1-3 carry the same answer.

The threshold comes from the history, never from hidden labels. Where `INSTRUCTIONS.md` says equal
fields identify the same item (`docs`, `citations`, corpus datasets) it starts at 0; where it says
they are "necessary, not sufficient" (`tickets`, `bugs`) it starts at 0.60. Two history records
with equal fields and different answers raise it to their similarity plus 0.05. Test 3 uses the
exact similarity because the estimate's standard error, about 0.04 at $J=0.5$, is too large for
the gap the threshold sits in (section 3).

**Content-level reuse (`content.py`).** Each tool output is compared with the outputs the same run
has already received in full. MinHash over number-masked shingles finds earlier outputs with
estimated similarity of at least 0.5. An exact, unmasked line diff against the best of them is
rendered as a `[reuse]` header naming the earlier output plus the differing lines, so every changed
number, identifier or setting is returned verbatim. The fold replaces the output only if it is at
most 80 % of its length; otherwise the agent gets the original. A test rebuilds the original from
each fold for the provided corpora and checks that it is identical.

# 3. Results

| config | accuracy | reused (wrong) | requests | tool calls | input tokens | time (s) | MinHash overhead (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 93.3% | - | 5,545 | 5,125 | 52.3M | 4,988 | 0 |
| task | 94.8% | 150 (0) | 3,738 (-33%) | 3,468 (-32%) | 36.0M (-31%) | 3,116 (-38%) | 2.9 |
| content | 91.9% | - | 5,483 (-1%) | 5,063 (-1%) | 51.1M (-2%) | 4,695 (-6%) | 23.5 |
| both | 93.3% | 147 (0) | 3,829 (-31%) | 3,556 (-31%) | 36.8M (-30%) | 3,207 (-36%) | 17.7 |

: Totals over 420 tasks. Overhead is index construction, lookups and content processing.
Per-dataset numbers are in `results/summary.md`.

![Cost of each configuration as a percentage of the baseline, per dataset.](figures/cost_by_dataset.png)

**Run-to-run variation.** The 270 tasks that `task` did not reuse were solved by the same plain
agent in `baseline` and in `task`; their total input tokens differ by 10 % (per dataset by -14 %
to +69 %). A difference of that size between two configurations is therefore not an effect. The
`citations` baseline also ran in a slower session; without `citations` the time saving of `task`
is 33 %.

**Task-level reuse.** All 297 reused answers pass `verify.py`; 117 of the 150 in `task` came from
`history.jsonl` and 33 from answers verified earlier in the same stream. A reused task costs a
1.4 ms lookup instead of an agent run of 13 requests, 125,000 input tokens and 11.9 s.

![Tasks reused (upper rows) and wrong answers reused (lower rows) against the similarity threshold, replayed without the model. Dashed line: the threshold derived from the history.](figures/threshold.png){width=84%}

- `tickets`, fields validated: 27 reuses with 8 wrong at 0.50, 20 with none wrong from 0.55 to
  0.65, 12 at 0.80. Hard negatives have similarity 0.49-0.53 to the record they imitate and reused
  duplicates 0.65 or more, so the derived 0.60 sits in a gap 0.12 wide.
- With the MinHash estimate in place of the exact similarity, the policy reuses 3 wrong answers at
  0.55; the estimate is off by 0.023 on average and 0.119 at most over the 414 pairs of the runs.
- On the six datasets where fields decide, no threshold gives a wrong reuse and every increase
  loses correct ones (reworded duplicates have similarity as low as 0.07).
- Without field validation every threshold below 1.0 reuses a wrong answer on some dataset (78
  wrong of 181 reused at 0.60).

**Content-level reuse.** Reading every file of a scenario in turn, the layer removes 32 %
(`hosts`), 40 % (`configs`), 56 % (`code`) and 41 % (`revisions`) of the characters, and nothing on
`threads` and `logs` (`results/folding.md`). In the agent runs only 234 of 4,022 tool outputs were
folded, because the agent mostly searches with `grep` and shell loops instead of reading similar
files one by one, and the 2 % change in input tokens is inside the run-to-run variation. On the
`revisions` tasks that the agent ran in all four configurations, 47 of 50 runs passed without
folding and 41 of 50 with it. A controlled comparison (`reading.py`) shows why: given every
revision in order in one request, the model answers 70 of 80 questions correctly from the full
text and 57 of 80 from the folds, which need 30 % fewer input tokens. The folds lose no
information, but a value that returns to its first value is simply not listed in the later fold,
and the model then reports the last change it can see.

![](figures/efficiency_vs_correctness.png){width=40%} ![](figures/overhead_vs_savings.png){width=42%}

*Figure 3. Left: input tokens saved against change in accuracy, one point per dataset and
configuration. Right: time spent in the MinHash code against agent time saved, `both`.*

**Overhead.** Building a dataset's index takes 0.08-0.69 s, a lookup 1.4 ms, the content layer
5.8 ms per tool output (0.5 % of the agent's time). `task` spends 2.9 s to save 1,872 s.

# 4. Discussion

**1. When is task reuse beneficial?** When the stream repeats requests whose identity can be
checked: here 36 % of the tasks, each answered in 1.4 ms instead of 13 model requests. The most
suitable tasks are those whose instructions name fields that decide the answer (scenario, kind and
target; a citation's DOI and graded fields): a duplicate can then be reworded freely and MinHash
only has to retrieve it. A duplicate removes the agent run entirely when a verified record has
equal fields, the text is similar enough for that dataset, and all such records agree.

**2. Is high similarity sufficient?** No. Ticket T-e08d15 and history record H-1b89e5 share
product, error code, platform, subject, greeting and closing (exact similarity 0.53, estimate
0.56) and differ in one paragraph: "The plan was upgraded yesterday; the app still displays the
old quota" against "The team plan was bought for ten seats; we have twenty people now". The
verified answers are R-02 and R-17. The policy declines the pair because 0.53 is below 0.60, and
it compares exact similarities so that the estimate's error cannot lift such a pair over the
threshold. History records with equal fields and different answers raise the threshold further,
and matching records that disagree block the reuse.

**3. How does the threshold affect performance?** Lowering it finds more duplicates and then
admits hard negatives: on `tickets` 12 reuses at 0.80, 20 at 0.60, 27 with 8 wrong at 0.50. One
threshold does not fit every dataset: the best single value without a wrong reuse (0.55) reuses
127 tasks in the replay, the per-dataset thresholds 147, because six datasets need no similarity
test once the fields match.

**4. When is content-level reuse effective?** When the agent reads several near-copies in full: on
`code` the adapters of one SDK differ in a few lines and folding removes 56 % of the characters.
On `logs` it removes nothing: every line has its own timestamp and request id, so no line is
equal, a fold would be longer than the original, and the layer returns the original. In the agent
runs the benefit was small everywhere because the agent searches instead of reading.

**5. Which optimization is more valuable?** Task-level reuse. It removes whole runs (-31 % tokens,
-32 % tool calls, -38 % time), made no wrong reuse in 297 and did not lower accuracy. Content-level
reuse changed each cost by a few percent at most, and on `revisions` it cost accuracy because the
model answers worse from differences than from full text. I would use task-level reuse whenever
requests repeat and verified answers exist, and content-level reuse only when requests are unique,
each needs many large near-identical files read in full, and the model handles differences well.

**6. Limitations.** Lexical similarity is not equivalence in either direction: four `tickets`
tasks with the same fields and the same verified answer as their nearest record have similarity
0.21-0.32 and were not reused, while hard negatives reach 0.53 because a ticket is mostly greeting
and closing and the cause is one sentence. The estimate's error (up to 0.12) is as large as the
gap between hard negatives and duplicates. Overhead outweighs savings where nothing repeats: on
`logs` and `threads` the content layer spends 6-8 ms per file for nothing. Improvement: before
computing the similarity, drop the shingles shared by history records that have equal fields but
different answers (the common template), so that the similarity measures the cause sentence.

# 5. Reproducing the results

```sh
git clone --recursive https://github.com/RixinLiu/comp580-a2-minhash-reuse
cd comp580-a2-minhash-reuse
python3 -m unittest test_reuse     # model-free checks
export GEMINI_API_KEY=...
python3 run.py                     # 8 datasets x 4 configurations -> results/*.jsonl
python3 reading.py                 # full text against folds on revisions
python3 analyze.py --sweep         # tables, threshold replay, figures
```

The reported records were produced with `python3 vertex.py <gcp-project>`, which takes the same
arguments as `run.py`. The MinHash seed is fixed (`minhash.SEED = 580`); `run.py` resumes from
`results/`; `hidden/` is read only by each dataset's `verify.py`.
