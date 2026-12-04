\begin{center}
{\Large Assignment 2: MinHash for Efficient Agent Trajectories}\\[4pt]
Rixin Liu (rl165), COMP 480/580, Fall 2026\\[2pt]
Code: \url{https://github.com/RixinLiu/comp580-a2-minhash-reuse}
\end{center}

# 1. Implementation

**MinHash and LSH (`minhash.py`).** Text is lower-cased and split into words; every three
consecutive words form a shingle, hashed to 64 bits with BLAKE2b. A signature holds the minima of
128 hash functions $h_i(x) = (a_i x + b_i) \bmod (2^{61}-1)$ drawn with a fixed seed, and the
fraction of equal components estimates the Jaccard similarity $J$. The LSH index stores a signature
under $b$ bands of $r$ rows; two items are candidates when one band is equal.

**Task-level reuse (`policy.py`).** A verified answer is returned without running the agent only
if a record passes four tests:

1. *Retrieval*: it is an LSH candidate ($b=64$, $r=2$: found with probability 0.93 at $J=0.2$).
2. *Validation*: the fields that the dataset's `INSTRUCTIONS.md` lists under "Validation" are
   equal after normalisation (product, error code and platform for `tickets`; scenario, kind and
   target for the corpus datasets).
3. *Similarity*: the exact Jaccard similarity of the shingle sets reaches a threshold.
4. *Agreement*: all records that pass tests 1-3 carry the same answer.

The threshold comes from `env/` only. It is 0 where `INSTRUCTIONS.md` says equal fields identify
the same item (`docs`, `citations`, corpus datasets) and 0.60 where it says they are "necessary,
not sufficient" (`tickets`, `bugs`); two history records with equal fields and different answers
raise it to their similarity plus 0.05. An agent answer is indexed only after `verify.py` passes
it.

**Content-level reuse (`content.py`).** MinHash over number-masked shingles finds earlier tool
outputs of the same run with estimated similarity of at least 0.5. The new output is replaced by a
`[reuse]` header naming the earlier output plus an exact, unmasked line diff against it, so every
changed number, identifier or setting is returned verbatim. If the fold is longer than 80 % of the
output, the agent gets the original. A unit test rebuilds the original from every fold.

# 2. Results

Datasets: `tickets`, `bugs`, `docs`, `citations`, `hosts`, `configs`, `code`, `revisions` (420
tasks). The four configurations use the unmodified Spartacus harness with `gemini-3.5-flash-lite`
and the same prompt, tools and turn limit; `content` passes the output of `read_file`, `bash` and
`grep` through `content.py`. Each configuration was run once.

| config | accuracy | reused (wrong) | requests | tool calls | input tokens | time (s) | overhead (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 93.3% | - | 5,545 | 5,125 | 52.3M | 4,988 | 0 |
| task | 94.8% | 150 (0) | 3,738 (-33%) | 3,468 (-32%) | 36.0M (-31%) | 3,116 (-38%) | 2.9 |
| content | 91.9% | - | 5,483 (-1%) | 5,063 (-1%) | 51.1M (-2%) | 4,695 (-6%) | 23.5 |
| both | 93.3% | 147 (0) | 3,829 (-31%) | 3,556 (-31%) | 36.8M (-30%) | 3,207 (-36%) | 17.7 |

: Totals over 420 tasks. Overhead is MinHash index construction, lookups and content processing.
Per-dataset numbers are in `results/summary.md`.

![Cost of each configuration as a percentage of the baseline, per dataset.](figures/cost_by_dataset.png){width=88%}

**Task-level reuse** answered 150 of 420 tasks without the agent, none wrongly, and cut input
tokens by 31 %. A reused task costs a 1.4 ms lookup instead of 13 requests, 125,000 input tokens
and 11.9 s. Figure 1 gives the costs per dataset. Replaying the stream at other thresholds
(Figure 2) shows:

![Tasks reused (upper rows) and wrong answers reused (lower rows) against the similarity threshold, replayed without the model. Dashed line: the threshold derived from the history.](figures/threshold.png){width=68%}

- `tickets`, fields validated: 27 reuses with 8 wrong at 0.50, 20 with none wrong from 0.55 to
  0.65, 12 at 0.80. Hard negatives have similarity 0.49-0.53 to the record they imitate, reused
  duplicates 0.65 or more.
- With the MinHash estimate in place of the exact similarity, 3 wrong answers are reused at 0.55:
  the estimate is off by up to 0.12.
- Without field validation, every threshold below 1.0 reuses a wrong answer on some dataset (78
  wrong of 181 reused at 0.60).

**Content-level reuse** did not help in the agent runs. Reading every file of a scenario in turn,
it removes 32 % (`hosts`), 40 % (`configs`), 56 % (`code`) and 41 % (`revisions`) of the
characters, but the agent mostly searches with `grep` instead of reading similar files one by one,
so only 234 of 4,022 tool outputs were folded. The 2 % change in input tokens is smaller than the
variation between two runs: the 270 tasks that `task` did not reuse were solved by the same plain
agent in `baseline` and `task`, and their input tokens differ by 10 %. On `revisions`, 47 of 50
agent runs passed without folding and 41 of 50 with it. Given every revision in order in one
request (`reading.py`), the model answers 70 of 80 questions from the full text and 57 of 80 from
the folds, with 30 % fewer input tokens: the folds lose no information, but the model reads
differences worse than full text.

![](figures/efficiency_vs_correctness.png){width=35%} ![](figures/overhead_vs_savings.png){width=37%}

*Figure 3. Left: input tokens saved against change in accuracy, one point per dataset and
configuration. Right: time spent in the MinHash code against agent time saved, `both`.*

**Overhead.** Building a dataset's index takes 0.08-0.69 s, a lookup 1.4 ms, the content layer
5.8 ms per tool output. `task` spends 2.9 s to save 1,872 s.

# 3. Discussion

**1. When is task reuse beneficial?** When the stream repeats requests whose identity can be
checked: here 36 % of the tasks. The most suitable tasks are those whose instructions name the
fields that decide the answer (scenario, kind and target; a citation's DOI): a duplicate can then
be reworded freely and MinHash only has to retrieve it. The agent run is eliminated when a
verified record has equal fields, the text is similar enough for that dataset, and all such
records agree.

**2. Is high similarity sufficient?** No. Ticket T-e08d15 and history record H-1b89e5 share
product, error code, platform, subject, greeting and closing (exact similarity 0.53, estimate
0.56) and differ in one sentence: "The plan was upgraded yesterday; the app still displays the old
quota" against "The team plan was bought for ten seats; we have twenty people now". The verified
answers are R-02 and R-17. The policy declines the pair because 0.53 is below 0.60, and it
compares exact similarities so that the estimate's error cannot lift the pair over the threshold.

**3. How does the threshold affect performance?** Lowering it finds more duplicates and then
admits hard negatives: on `tickets` 12 reuses at 0.80, 20 at 0.60, 27 with 8 wrong at 0.50. A
single threshold is not appropriate: the best one without a wrong reuse (0.55) reuses 127 tasks in
the replay and the per-dataset thresholds 147, because six datasets need no similarity test once
the fields match (their reworded duplicates have similarity as low as 0.07).

**4. When is content-level reuse effective?** When the agent reads several near-copies in full: on
`revisions`, with every revision read in order, the folds need 30 % fewer input tokens. On `logs`
it saves nothing: every line has its own timestamp and request id, so no line is equal and the
layer returns the original.

**5. Which optimization is more valuable?** Task-level reuse. It removes whole runs (-31 % tokens,
-32 % tool calls, -38 % time), made no wrong reuse and did not lower accuracy. Content-level reuse
changed each cost by a few percent at most and cost accuracy on `revisions`. I would use
task-level reuse whenever requests repeat and verified answers exist, and content-level reuse only
when requests are unique and each needs many large near-identical files read in full.

**6. Limitations.** Lexical similarity is not equivalence: four `tickets` tasks with the same
fields and the same answer as their nearest record have similarity 0.21-0.32 and were not reused,
while hard negatives reach 0.53 because a ticket is mostly greeting and closing and the cause is
one sentence. Overhead outweighs savings where nothing repeats: on `logs` and `threads` the
content layer spends 6-8 ms per file and folds nothing. Improvement: before computing the
similarity, drop the shingles shared by history records with equal fields and different answers
(the common template), so that the similarity measures the cause sentence.

# Reproduce

```sh
git clone --recursive https://github.com/RixinLiu/comp580-a2-minhash-reuse
cd comp580-a2-minhash-reuse
export GEMINI_API_KEY=...
python3 run.py --out rerun                     # 8 datasets x 4 configurations
python3 reading.py --out rerun/reading.jsonl   # full text against folds on revisions
python3 analyze.py --results rerun --sweep     # tables, threshold replay, figures
```

`results/` holds the reported records; `python3 analyze.py --sweep` rebuilds the tables and
figures from them without a key. The MinHash seed is fixed (`minhash.SEED = 580`). `hidden/` is
read only by each dataset's `verify.py`.
