---
title: "Assignment 2: MinHash for Efficient Agent Trajectories"
author: "Rixin Liu (rl165) — COMP 480/580, Fall 2026"
---

Code: <https://github.com/RixinLiu/comp580-a2-minhash-reuse>

**Summary.** On 420 tasks from eight datasets, task-level reuse answered 150 tasks without the
agent, none of them wrongly, and cut input tokens by 31 %, model requests by 33 % and time by 38 %
with accuracy at 94.8 % against the baseline's 93.3 %. Content-level reuse folds 32-56 % of the
characters when the files of a corpus scenario are read one after another, and every fold is
exact. In the agent runs it had little to fold (6 % of the tool outputs), input tokens did not
change measurably, and the pass rate on `revisions` fell. Section 3.3 traces that fall to how the
model reads a fold: in a controlled comparison it answers the same questions correctly 88 % of the
time from the full text and 71 % of the time from folds, for 30 % fewer input tokens.

# 1. Setup

**Datasets.** Eight of the ten provided: the four record-based ones (`tickets`, `bugs`, `docs`,
`citations`) and four corpus-based ones (`hosts`, `configs`, `code`, `revisions`), 420 incoming
tasks in total. `threads` and `logs` are left out of the agent runs; section 3.3 reports what the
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
policy lookup plus the agent run, summed over tasks, and includes the content layer's processing;
waiting for a free worker is not counted.

**How the runs were made.** The 1,680 agent-or-reuse runs (420 tasks, four configurations) were
executed once each, on 3–4 December 2026, by a classmate on an Apple M5 laptop (Python 3.14) with
twelve agent runs in flight. The model was reached through Vertex AI, because my Gemini API key is
limited to 500 requests a day. `vertex.py` is the launcher used: it sends the harness's requests
to the Vertex endpoint with an OAuth token, and it merges the results of one turn's tool calls into
one turn, which Vertex requires and the harness does not do. The harness files are not edited and
the model receives the same content. I regraded all 1,680 recorded answers with the local
`verify.py`; every verdict agrees with the recorded one.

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

# 3. Results

## 3.1 The four configurations

Table 1 gives the totals over the eight datasets and Figure 1 the cost of each configuration per
dataset; the per-dataset numbers are in the appendix. Percentages are changes against the baseline.
"Overhead" is the time spent in my code: building the index, the lookups, and the content layer.

| config | accuracy | reused (wrong) | requests | tool calls | input tokens | time (s) | overhead (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 93.3% (392) | – | 5,545 | 5,125 | 52.3M | 4,988 | 0 |
| task | 94.8% (398) | 150 (0) | 3,738 (-33%) | 3,468 (-32%) | 36.0M (-31%) | 3,116 (-38%) | 2.9 |
| content | 91.9% (386) | – | 5,483 (-1%) | 5,063 (-1%) | 51.1M (-2%) | 4,695 (-6%) | 23.5 |
| both | 93.3% (392) | 147 (0) | 3,829 (-31%) | 3,556 (-31%) | 36.8M (-30%) | 3,207 (-36%) | 17.7 |

: Totals over 420 tasks.

![Cost of each configuration as a percentage of the baseline, per dataset.](figures/cost_by_dataset.png)

**How much is noise.** Each configuration was run once, and the agent is not deterministic. The
270 tasks that `task` did not reuse were solved by the same plain agent in `baseline` and in
`task`, so the difference between those two sets of runs is noise alone: total input tokens differ
by 10 %, and per dataset by -14 % to +69 % (Table 3, third column); 250 against 248 runs passed.
Differences of that size between configurations are therefore not evidence of an effect. The
effect of task-level reuse is three times larger and has the same sign on every dataset and
metric. For `citations` the times also mix two sessions: the laptop slept during the run, and the
`baseline` and `content` streams of `citations` finished after it woke. Request and token counts
do not depend on that.

## 3.2 Task-level reuse

**Correctness.** `task` reused 150 answers and `both` 147; all 297 pass `verify.py`. Of the 150,
117 came from `history.jsonl` and 33 from answers the agent produced and the verifier passed
earlier in the same stream. Accuracy did not fall, because a reused answer is a verified one while
the agent fails 7 % of the tasks it runs.

**Savings.** A reused task costs a lookup of 1.4 ms on average instead of an agent run of 13.2
requests, 125,000 input tokens and 11.9 s. Reusing 36 % of the tasks therefore removes about a
third of every cost.

**The threshold.** Figure 2 replays each stream without the model for thresholds from 0 to 1 and
for three variants of the policy. A task the policy declines takes the baseline agent's recorded
answer, and a reused answer is graded by `verify.py`.

![Tasks reused (upper rows) and wrong answers reused (lower rows) against the similarity threshold. Dashed line: the threshold `policy.py` derived from the history.](figures/threshold.png)

- On `tickets`, with fields validated, a threshold of 0.50 reuses 27 answers of which 8 are wrong;
  from 0.55 to 0.65 it reuses 20 and none is wrong; at 0.80 it reuses 12. The hard negatives of
  this dataset have similarity 0.49–0.53 to the record they imitate and the reused duplicates have
  0.65 or more, so the derived threshold of 0.60 sits inside a gap 0.12 wide.
- With the MinHash estimate in place of the exact similarity, the same policy reuses 3 wrong
  answers at 0.55. Over the 414 task–record pairs of the runs the estimate differs from the exact
  value by 0.023 on average and by 0.119 at most (Figure 3), which is too much for a gap of 0.12.
- On `bugs` the policy is safe from 0.25 upwards. The derived 0.60 reuses 17 answers where 0.25
  would have reused 22; the history holds no evidence that would justify the lower value.
- On the other six datasets no threshold produces a wrong reuse once the fields are validated, and
  every increase of the threshold loses correct reuses: these duplicates are reworded, with
  similarity as low as 0.07.
- "Similarity only" (no field validation) reuses a wrong answer on some dataset at every
  threshold below 1.0: 78 wrong answers out of 181 reused at 0.60, and 10 out of 98 at 0.90.

![MinHash estimate against exact Jaccard similarity for the nearest record of each task.](figures/estimate_vs_exact.png){width=45%}

## 3.3 Content-level reuse

**Without a model.** When every file of a scenario is read in listing order, which is the most
repetition an agent could meet, the layer removes 32–56 % of the characters on the four corpus
datasets of this report and nothing on `threads` and `logs` (Table 2).

<!-- include: ../results/folding.md -->

: Content layer on the files of each corpus, no model involved.

**In the agent runs.** The agent met far less repetition than that. In `content`, 234 of 4,022
tool outputs were folded (5.8 %) and the characters returned by the tools fell by 4.4 %. The
transcripts of the `revisions` runs I made locally show why: the agent reads `history.jsonl` once
(30,000 characters, the largest output of a run and unlike any other) and then mostly searches the
scenario with `grep` and shell loops instead of reading its files one by one. On `hosts` 3 of 258
outputs were folded. Input tokens fell by 2 % overall, which is inside the noise of section 3.1.

Table 3 restricts the comparison to the tasks that the agent ran in all four configurations. Each
of them has two runs without folding (`baseline`, `task`) and two with it (`content`, `both`).

<!-- include: ../results/content_effect.md -->

: Runs with folding against runs without, on the tasks the agent ran in all four configurations.
The third column compares the two sets of runs *without* folding and so shows noise only.

Over all datasets 498 of 540 runs passed without folding and 485 with it. Most of the difference
is on `revisions` (47 against 41 of 50), and there it is confined to runs that contained a fold.

**The cause on `revisions`.** In four of the tasks that failed only with folding, the value asked
about changes in one revision and later returns to the value of the first revision; for example
the minimum password length of POL-1532 is 14, 12, 12, 12, 12, 12, 14 over seven revisions. When the
revisions are read in order, each is folded against `v01`, so the fold of `v07` does not list that
line: by the rule in
the fold's header an unlisted line is unchanged, which is correct, but the model has to draw that
conclusion from a line that is not there. The task asks which revision set the current value; the
correct answer is `v07`, and both folded runs answered `v02`, the last revision whose fold shows
the line. The other three tasks show the same pattern (`12` for a value that is back at `24`, a
count of 2 for three changes, `v06` for `v08`).

**A controlled comparison.** Two agent runs of one task rarely read the same files, so
`reading.py` fixes the reading instead: for each of the 40 `revisions` tasks the model receives
`INSTRUCTIONS.md`, the task and the `read_file` output of every revision in order, and answers in
one request without tools, twice. Only the form of the outputs differs.

<!-- include: ../results/reading.md -->

: One-request answers to the 40 `revisions` tasks, two per task and form.

With the full text 70 of 80 answers pass, with folds 57 of 80, for 30 % fewer input tokens. The
loss is concentrated in the `introduced_in` questions (20 of 26 against 12 of 26), whose answer
depends on the last change of a value. Eight tasks pass both times with the full text and never
with folds; three tasks go the other way. The four tasks described above get the same wrong
answers from folds as in the agent runs (`v02`, `v06`, `12`, a count of 2). The folds preserve the
information, and this model still answers worse from them: for this kind of question, folding
trades 17 points of accuracy for 30 % of the input tokens.

I tried one remedy: a fold also repeated, with its own marker, each line that an earlier fold had
shown as changed and that was unchanged again. In the same comparison, with one answer per task, it passed 30 of 40
against 29 of 40 for the folds as they are, and the model still answered `v02` and `12` on the
tasks above, so the rule is not in `content.py`.

## 3.4 Overhead against savings

![Time spent in the MinHash code against agent time saved, `both` configuration.](figures/overhead_vs_savings.png){width=60%}

Building the index of a dataset's history takes 0.08–0.69 s once, a lookup 1.4 ms on average and
12 ms at most, and the content layer 5.8 ms per tool output, which is 0.5 % of the agent's time.
In `task` the total overhead is 2.9 s against 1,872 s of agent time saved. The content layer's
23.5 s bought no measurable saving in these runs.

![Input tokens saved against change in accuracy, one point per dataset and configuration.](figures/efficiency_vs_correctness.png){width=60%}

# 4. Discussion

**1. When is task reuse beneficial?** When the stream repeats requests whose identity can be
checked. Here 36 % of the tasks were answered without the agent, each for 1.4 ms instead of 13
model requests and 125,000 input tokens. The most suitable tasks are those whose
`INSTRUCTIONS.md` names fields that decide the answer: a corpus question is fixed by scenario,
kind and target, a citation by its DOI and graded fields. There a duplicate can be reworded freely
(reused pairs have similarity down to 0.07), and MinHash only has to retrieve the candidates. On
`tickets` and `bugs` the fields do not decide, and only near-verbatim copies (similarity of 0.65
or more) are reused. A duplicate removes the agent run entirely when a verified record has equal
fields, the text is similar enough for that dataset, and all such records agree on the answer.

**2. Is high similarity sufficient?** No. Ticket T-e08d15 and history record H-1b89e5 have the
same product, error code, platform, subject, greeting and closing, exact similarity 0.53 and a
MinHash estimate of 0.56. They differ in one paragraph: "The plan was upgraded yesterday; the app
still displays the old quota" against "The team plan was bought for ten seats; we have twenty
people now". The verified answers are R-02 and R-17. The policy declines this pair because 0.53 is
below the 0.60 that the dataset's "necessary, not sufficient" rule sets, and it uses the exact
similarity because the estimate's error could carry such a pair over the threshold. Eight
`tickets` tasks were declined at similarity 0.49–0.53; the agent solved six of them, and all six
answers differ from the answer of the nearest record. Two further guards exist: history records
with equal fields and different answers raise the threshold above their own similarity, and
records that match but disagree block the reuse.

**3. How does the threshold affect performance?** Lowering it finds more duplicates and, at some
point, admits hard negatives: on `tickets` 12 reuses at 0.80, 20 at 0.60, and 27 with 8 wrong ones
at 0.50. A single threshold is not appropriate. In the replay of Figure 2, the best single
threshold without a wrong reuse on any dataset is 0.55 and reuses 127 tasks; the per-dataset
thresholds derived from the history reuse 147, because six datasets need no similarity test once
the fields match and lose reworded duplicates to any threshold. Without field validation no
threshold below 1.0 is safe on all eight datasets.

**4. When is content-level reuse effective?** When the agent reads several near-copies in full
and the question is about what differs. On the `code` corpus the adapters of one SDK differ in a
few lines, and reading them in turn costs 56 % fewer characters with folding; under fixed reading the `revisions` questions need 30 % fewer input tokens with folds (Table 4), at the cost in accuracy shown there. On
`logs` and `threads` the same method saves nothing: every log line carries its own timestamp and
request id, so two logs have similar shingles once numbers are masked but no equal line, a fold
would be longer than the original, and the layer returns the original. In the agent runs the
benefit was small on every dataset for a different reason: the agent searches instead of reading,
so few outputs repeat.

**5. Which optimization is more valuable?** Task-level reuse, on these datasets. It removes whole
runs (-31 % tokens, -32 % tool calls, -38 % time), made no wrong reuse in 297, and does not lower
accuracy. Content-level reuse changed tokens, tool calls and time by a few percent at most, inside
the noise, and it has a risk that task-level reuse does not have: its output is exact, but the
model must combine it with an earlier output, and on `revisions` the model did that worse than it
read the full text. I would prefer task-level reuse whenever the stream repeats requests and
verified answers exist. Content-level reuse is the one to choose when requests are unique, each
needs many large near-identical files read in full, and the model is able to work from
differences; the two combine without interfering (`both`).

**6. Limitations.** (a) Lexical similarity is not equivalence in either direction. Four `tickets`
tasks have the same fields and the same verified answer as their nearest record at similarity
0.21–0.32 (the same cause in other words) and were not reused, while the hard negatives sit at
0.49–0.53 because a ticket is mostly greeting, version line and closing, and the cause is one
sentence. (b) The estimate's error (0.03 typical, 0.12 at most with 128 hash functions) is the
same size as the gap between hard negatives and duplicates, so the final decision cannot rest on
it. (c) Overhead outweighs savings where nothing repeats: on `logs` and `threads` the content
layer spends 6–8 ms per file for no saving, and with 60–140 history records an exact scan would
be as fast as the LSH index. (d) An exact fold can still cost accuracy, as section 3.3 shows: the information is preserved,
but this model reads full text better than differences.
One improvement for (a): compare only the part of the text that can discriminate. Shingles that
occur in history records with equal fields but different answers (the shared template) would be
removed before the similarity is computed, so that the similarity measures the cause sentence and
separates duplicates from hard negatives by more than 0.12.

# 5. Reproducing the results

```sh
git clone --recursive https://github.com/RixinLiu/comp580-a2-minhash-reuse
cd comp580-a2-minhash-reuse
python3 -m unittest test_reuse          # no model calls

export GEMINI_API_KEY=...               # or: gcloud auth login, and vertex.py below
python3 run.py                          # 8 datasets x 4 configurations -> results/*.jsonl
python3 vertex.py <gcp-project>         # the same through Vertex AI, as the reported runs
python3 reading.py                      # the fixed-reading comparison of section 3.3
python3 analyze.py --sweep              # tables, threshold replay, figures
```

`run.py` resumes from `results/`, so an interrupted run continues with the same command. The
MinHash seed is fixed (`minhash.SEED = 580`). The model is not deterministic, so request and token
counts vary between runs by the amounts shown in section 3.1. `hidden/` is read only by each
dataset's own `verify.py`.

# Appendix: per-dataset results

<!-- include: ../results/summary.md -->

: The four configurations on each dataset. "Overhead" is index construction plus lookups plus
content processing.
