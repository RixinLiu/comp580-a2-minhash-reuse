# MinHash reuse for agent trajectories (COMP 480/580, Assignment 2)

Three files hold the implementation; everything else runs or measures them.

| File | What it does |
|---|---|
| `minhash.py` | Three-word shingles, 128-component MinHash signatures, banded LSH index. Standard library only. |
| `policy.py` | Task-level reuse: decides whether a verified earlier answer can be returned without running the agent. |
| `content.py` | Content-level reuse: replaces a tool output that repeats an earlier one with a reference and an exact line diff. |
| `run.py` | Runs the Spartacus agent on the datasets in the four configurations and records per-task metrics. |
| `analyze.py` | Builds the tables and figures in the report from those records, including the threshold sweep. |
| `reading.py` | Controlled comparison of full and folded text: the model answers each `revisions` task from fixed reading. |
| `test_reuse.py` | Model-free checks of the three files above. |
| `vertex.py` | Optional launcher: the same `run.py`, with the model reached through Vertex AI instead of an API key. |

The assignment repository and the Spartacus harness are git submodules under `vendor/`, pinned to
the commits the experiments used. Neither is modified.

## Setup

```sh
git clone --recursive https://github.com/RixinLiu/comp580-a2-minhash-reuse
cd comp580-a2-minhash-reuse
export GEMINI_API_KEY=...          # read by Spartacus
python3 -m unittest test_reuse     # no model calls
```

Python 3.9 or newer. `run.py` and the three implementation files need nothing beyond the standard
library; `analyze.py` needs `matplotlib` for the figures.

## Reproducing the experiments

```sh
# the four configurations on the eight datasets of the report (these are the defaults)
python3 run.py --datasets tickets bugs docs citations hosts configs code revisions \
               --configs baseline task content both

# the fixed-reading comparison of full and folded text (160 model requests)
python3 reading.py

# tables, threshold sweep and figures
python3 analyze.py --sweep

# the report
report/build.sh
```

The records in `results/` were produced through Vertex AI, with the same arguments:

```sh
gcloud auth login
python3 vertex.py <gcp-project>        # then any run.py arguments
```

`vertex.py` changes where the harness's requests are sent and how they are authenticated, and puts
the results of one turn's tool calls into one turn, which Vertex AI requires. It edits no file.

`results/` holds the records of the reported runs; delete it to start from nothing.
`run.py` writes one JSON line per task to `results/<dataset>.<config>.jsonl` and resumes from those
files, so an interrupted run continues where it stopped. The key can also be put in a `.env` file
beside `run.py`; if only `OPENROUTER_API_KEY` is set, the same model is called through OpenRouter
over the harness's OpenAI-format route. Useful options: `--limit N` (first N tasks
of each dataset), `--workers N` (agent runs in flight), `--rpm N` (stay under a requests-per-minute
quota; the time spent waiting is excluded from the reported times), `--threshold X` (fix the
task-reuse threshold instead of deriving it from the history). A dataset can also be given as a path
to any directory with the same layout (`env/`, `verify.py`).

The model (`gemini-3.5-flash-lite`), the prompt, the tool set and the turn limit are constants at
the top of `run.py` and are the same in every configuration. MinHash uses a fixed seed
(`minhash.SEED`); the agent itself is not deterministic, so token counts vary slightly between runs.

## What is never read

`hidden/` is read only by each dataset's own `verify.py`, which `run.py` and `analyze.py` call as a
subprocess. The policy and the content layer see `env/` only, and each agent run gets a working
directory that contains the files its `INSTRUCTIONS.md` lists and nothing else.
