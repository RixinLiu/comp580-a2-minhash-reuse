---
title: "Assignment 2: MinHash for Efficient Agent Trajectories"
author: "Rixin Liu (rl165) — COMP 480/580, Fall 2026"
---

Code: <https://github.com/RixinLiu/comp580-a2-minhash-reuse>

# 1. Setup

**Datasets.** Eight of the ten provided: the four record-based ones (`tickets`, `bugs`, `docs`,
`citations`) and four corpus-based ones (`hosts`, `configs`, `code`, `revisions`), 420 incoming
tasks in total. `threads` and `logs` are left out of the agent runs; section 3.4 reports what the
content layer does on their files without a model.

**Agent.** The Spartacus harness and the assignment repository are used unmodified, as git
submodules pinned to the commits the runs used. Every configuration uses `gemini-3.5-flash-lite`,
the same one-line prompt ("Read INSTRUCTIONS.md and follow it: solve the task in task.json and write
answer.json."), the same tools and a limit of 40 turns. Each task runs in its own directory that
holds the dataset's `env/` files, the task as `task.json` and, for corpus datasets, the files of
the task's scenario.

**Configurations.** `baseline` is the agent alone. `task` consults `policy.py` before the agent and
returns a verified earlier answer when the policy allows it. `content` passes the output of
`read_file`, `bash` and `grep` through `content.py`. `both` does both. In `task` and `both` the
tasks arrive in the order of their `seq` field, and an agent answer is indexed only after
`verify.py` passes it.

**Metrics.** Accuracy is the share of tasks whose `answer.json` passes the dataset's `verify.py`.
Model requests, tool calls and input tokens are counted from the harness's own events. Time is the
policy lookup plus the agent run, and includes the content layer's processing.

# 2. Implementation

## 2.1 MinHash and LSH (`minhash.py`)

Text is lower-cased and split into alphanumeric words; a shingle is three consecutive words. A
shingle is mapped to a 64-bit integer $x$ with BLAKE2b, and the 128 hash functions are
$h_i(x) = (a_i x + b_i) \bmod (2^{61}-1)$ with $a_i, b_i$ drawn once from a fixed seed. Component
$i$ of a signature is $\min_x h_i(x)$, and the estimate of the Jaccard similarity of two sets is
the fraction of equal components. The LSH index cuts a signature into $b$ bands of $r$ rows and
stores each item under every band; two items become candidates when one band is equal, which
happens with probability $1-(1-J^r)^b$.

## 2.2 Task-level reuse (`policy.py`)

A verified answer is reused only when a record passes four tests.

1. **Retrieval.** The task's signature is looked up in an LSH index of the verified records
   ($b=64$, $r=2$, so a record at $J=0.2$ is retrieved with probability 0.93).
2. **Validation.** The fields that the dataset's `INSTRUCTIONS.md` lists under "Validation" must be
   equal after normalisation: product, error code and platform for `tickets`; exception, top frame
   and version series for `bugs`; identifier and status class for `docs`; the five graded values
   for `citations`; scenario, kind and target for the corpus datasets.
3. **Similarity.** The exact Jaccard similarity of the two shingle sets must reach a threshold.
4. **Agreement.** All records that pass tests 1–3 must carry the same answer.

The threshold is derived from the verified history and never from hidden labels. For `docs`,
`citations` and the corpus datasets, `INSTRUCTIONS.md` states that equal fields identify the same
item, so the threshold starts at 0. For `tickets` and `bugs` it states that equal fields are
"necessary, not sufficient", so the threshold starts at 0.60. In both cases, any two history
records that have equal fields and different answers raise the threshold to their similarity plus
0.05, because a task that similar to a record can still need a different answer.

Test 3 uses the exact similarity instead of the MinHash estimate because the estimate's standard
error with 128 hash functions is $\sqrt{J(1-J)/128} \approx 0.04$ at $J=0.5$, and section 3.2 shows
that the gap the threshold has to sit in is only 0.12 wide. The exact value costs one set
intersection for each record that already passed tests 1 and 2.

## 2.3 Content-level reuse (`content.py`)

Each output of `read_file`, `bash` and `grep` is compared with the outputs that the same agent run
has already received in full.

1. MinHash over shingles with numbers masked finds the earlier outputs with estimated similarity
   of at least 0.5 (LSH with $b=32$, $r=4$).
2. An exact line diff against each of the three most similar ones gives the lines that differ.
   The diff is never masked, so a changed number, identifier or setting is returned verbatim, and
   so is a line that exists on one side only.
3. The folded output is a `[reuse]` header that names the earlier output, followed by the diff
   hunks. It replaces the original only if it is at most 80 % of the original's length; otherwise
   the agent receives the original output unchanged.

Only outputs that were returned in full can be the base of a later fold, so the agent never has to
resolve one fold against another. A test (`test_reuse.py`) rebuilds the original text from the
fold and the earlier output for the files of the provided corpora and checks that it is identical.
