\begin{center}
{\Large Assignment 2: MinHash for Efficient Agent Trajectories}\\[4pt]
Rixin Liu (rl165), COMP 480/580, Fall 2026\\[2pt]
Code: \url{https://github.com/RixinLiu/comp580-a2-minhash-reuse}
\end{center}

# 1. Implementation

**minhash.py.** I lowercase the text, split it into words and take every 3 consecutive words as a
shingle. Each shingle is hashed to a 64-bit integer with BLAKE2b. The 128 hash functions are
$h_i(x) = (a_i x + b_i) \bmod (2^{61}-1)$, with $a_i$ and $b_i$ drawn once from a fixed seed. The
signature is the 128 minima, and the fraction of positions where two signatures agree is the
estimate of their Jaccard similarity $J$. For search I use banded LSH: the signature is cut into
$b$ bands of $r$ rows, and two items are candidates if they agree on at least one band.

**policy.py (task-level reuse).** For an incoming task I first get candidates from an LSH index
over the history. I use $b=64$ and $r=2$, which still finds a pair with $J=0.2$ with probability
0.93. The answer of a candidate is reused only if

- the fields that `INSTRUCTIONS.md` lists under "Validation" match after normalization (product,
  error code and platform for `tickets`; scenario, kind and target for the corpus datasets),
- the exact Jaccard similarity of the two shingle sets is at least the threshold, and
- all candidates that pass these two checks have the same answer.

Otherwise the agent runs as usual, and its answer goes into the index only after `verify.py` passes
it. The threshold is set from the files in `env/`. It is 0 when `INSTRUCTIONS.md` says that equal
fields identify the same item (`docs`, `citations`, the corpus datasets), and 0.60 when it says the
fields are "necessary, not sufficient" (`tickets`, `bugs`). If the history contains two records
with the same fields but different answers, the threshold is raised to their similarity + 0.05.

**content.py (content-level reuse).** Within one agent run I keep the tool outputs that were
returned in full. For a new output, MinHash finds earlier outputs with estimated similarity of at
least 0.5. Numbers are masked for this step so that files which differ only in values still match.
Then I take an ordinary line diff against the best match, this time without masking, and return a
`[reuse]` header that names the earlier output, followed by the changed lines. The diff is exact,
so a changed number, identifier or setting always shows up verbatim. If the folded version is not
at least 20% shorter, the original output is returned. `test_reuse.py` checks that the original can
be rebuilt from every fold.

# 2. Results

I used `tickets`, `bugs`, `docs`, `citations`, `hosts`, `configs`, `code` and `revisions`, 420
tasks in total. All four configurations run the unmodified Spartacus harness with
`gemini-3.5-flash-lite`, the same prompt, the same tools and the same turn limit. With content
reuse on, the output of `read_file`, `bash` and `grep` goes through `content.py`. Every
configuration was run once.

| config | accuracy | reused (wrong) | requests | tool calls | input tokens | time (s) | overhead (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 93.3% | - | 5,545 | 5,125 | 52.3M | 4,988 | 0 |
| task | 94.8% | 150 (0) | 3,738 (-33%) | 3,468 (-32%) | 36.0M (-31%) | 3,116 (-38%) | 2.9 |
| content | 91.9% | - | 5,483 (-1%) | 5,063 (-1%) | 51.1M (-2%) | 4,695 (-6%) | 23.5 |
| both | 93.3% | 147 (0) | 3,829 (-31%) | 3,556 (-31%) | 36.8M (-30%) | 3,207 (-36%) | 17.7 |

: Totals over the 420 tasks. Overhead is the time spent in my MinHash code (building the index,
lookups, content processing). Per-dataset numbers are in `results/summary.md`.

Task-level reuse works well. 150 of the 420 tasks were answered directly from the index and none
of these answers was wrong. This removes about a third of the requests, tool calls and input
tokens. A reused task costs a 1.4 ms lookup, while an agent run takes on average 13 requests, 125k
input tokens and 11.9 s. Figure 1 shows the costs per dataset.

![Cost of each configuration relative to the baseline (= 100%), per dataset.](figures/cost_by_dataset.png){width=80%}

I also replayed the task streams offline with thresholds from 0 to 1 (Figure 2).

- On `tickets`, with the fields validated, a threshold of 0.50 reuses 27 tasks but 8 of them are
  wrong. From 0.55 to 0.65 it reuses 20 with none wrong, and at 0.80 only 12. Hard negatives have
  similarity 0.49-0.53 to the record they imitate and real duplicates 0.65 or more, so 0.60 lies
  in the gap.
- If I compare the MinHash estimate instead of the exact Jaccard similarity, 3 wrong answers get
  through at 0.55. The estimate is off by up to 0.12, which is as wide as that gap. That is why the
  final check uses the exact value.
- Without the field check no threshold below 1.0 is safe: at 0.60, 78 of 181 reused answers are wrong.

![Tasks reused (upper rows) and wrong answers reused (lower rows) per threshold. Dashed: the threshold my policy picks.](figures/threshold.png){width=57%}

Content-level reuse did not pay off in the agent runs. If I pass every file of a scenario through
it one after another, it removes 32% of the characters on `hosts`, 40% on `configs`, 56% on `code`
and 41% on `revisions`. But the agent rarely reads files this way, it mostly uses `grep`. Only 234
of 4,022 tool outputs were folded and input tokens went down by 2%. This is within noise: the 270
tasks that were not reused in `task` are solved by the same plain agent as in `baseline`, and their
token totals still differ by 10% between the two runs.

Accuracy on `revisions` also went down. On the 25 tasks that the agent ran in all four
configurations, 47 of 50 runs passed without folding and 41 of 50 with it. To check whether folding
is the cause, I ran a separate test (`reading.py`) where the model gets all revisions of a document
in order in a single request, either as full text or folded. With full text it answered 70 of 80
questions correctly and with folds 57 of 80, using 30% fewer input tokens. The folds contain the
same information, so the model is just worse at answering from diffs than from full text.

The overhead is small. Building the index takes 0.08-0.69 s per dataset and a lookup 1.4 ms, which
adds up to 2.9 s for `task` against 1,872 s of agent time saved. The content layer needs 5.8 ms per
tool output.

\begin{figure}[!htb]
\centering
\includegraphics[width=0.29\textwidth]{figures/efficiency_vs_correctness.png}\hspace{2em}
\includegraphics[width=0.31\textwidth]{figures/overhead_vs_savings.png}
\caption{Left: tokens saved vs. change in accuracy, per dataset and configuration. Right: MinHash time vs. agent time saved (\texttt{both}).}
\end{figure}

# 3. Discussion

**Q1. When is task reuse beneficial?** When the same request comes in more than once (36% of the
tasks in my runs) and there is a reliable way to tell that it is the same request. The best
case is a dataset whose instructions say which fields determine the answer (scenario, kind and
target, or the DOI of a citation). Then the wording of the duplicate does not matter and MinHash is
only needed to find the record. The agent can be skipped completely when a verified record has the
same fields, its text is similar enough for that dataset, and no other matching record disagrees.

**Q2. Is high similarity sufficient?** No. Here is a pair from `tickets`. A new ticket and an old
one in the history are both about "storage quota exceeded" in the same product on macOS, and they
have the same subject line, greeting, troubleshooting steps and signature. Only the middle part is
different. The new ticket says "The plan was upgraded yesterday; the app still displays the old
quota" and the old one says "The team plan was bought for ten seats; we have twenty people now".
The first is fixed by signing out and in again, the second by buying more storage, so reusing the
old answer would be wrong. Their Jaccard similarity is 0.53 (the MinHash estimate is 0.56) and my
policy rejects the pair because 0.53 is below 0.60. The check uses the exact similarity, because
an estimate that comes out too high could push such a pair over the threshold.

**Q3. How does the threshold affect performance?** A lower threshold finds more duplicates, but at
some point it lets hard negatives in. On `tickets` there are 12 reuses at 0.80, 20 at 0.60, and 27
at 0.50 of which 8 are wrong. I don't think one threshold fits all datasets. The best single
threshold without a wrong reuse is 0.55 and it reuses 127 tasks in the replay, while per-dataset
thresholds reuse 147. The difference comes from the six datasets where matching fields are already
enough. There a reworded duplicate can have similarity as low as 0.07, so a threshold only
loses correct reuses.

**Q4. When is content-level reuse effective?** When the agent reads several nearly identical files
in full. On `revisions`, with all versions read in order, the folded input has 30% fewer tokens. On
`logs` it saves nothing. Every log line has its own timestamp and request id, so no two lines are
equal and `content.py` returns the original.

**Q5. Which optimization is more valuable?** Task-level reuse. It skips whole agent runs (-31%
tokens, -32% tool calls, -38% time), it never reused a wrong answer, and accuracy did not go down.
Content-level reuse changed the costs by a few percent at most and it hurt accuracy on `revisions`.
I would turn on task-level reuse whenever requests repeat and verified answers are available, and
content-level reuse only if the requests are all different, each needs many large and nearly
identical files read in full, and the model is known to work well with diffs.

**Q6. What are the limitations?** MinHash only sees word overlap. Four `tickets` tasks have the
same fields and the same correct answer as their nearest history record, but their similarity is
only 0.21-0.32, so they were not reused. Hard negatives reach 0.53 because most of a ticket is
greeting and closing and the actual cause is one sentence. The overhead is
wasted when nothing repeats: on `logs` and `threads` the content layer spends 6-8 ms per file and
never folds anything. One improvement would be to remove the template before comparing, i.e. drop
the shingles that are shared by history records with the same fields but different answers. Then
the similarity is measured on the sentence that describes the cause.

# Reproduce

```sh
git clone --recursive https://github.com/RixinLiu/comp580-a2-minhash-reuse
cd comp580-a2-minhash-reuse
export GEMINI_API_KEY=...
python3 run.py --out rerun                     # 8 datasets x 4 configurations
python3 reading.py --out rerun/reading.jsonl   # full text vs. folds on revisions
python3 analyze.py --results rerun --sweep     # tables, threshold replay, figures
```

My records are in `results/`; `python3 analyze.py --sweep` rebuilds the tables and figures from them
without an API key. The seed is fixed (`minhash.SEED = 580`) and `hidden/` is only read by `verify.py`.
