"""Run the agent on the provided datasets, with or without the two reuse layers.

    python run.py                                   # the eight datasets, all four configurations
    python run.py --datasets tickets configs --configs baseline task

Four configurations use the same model, prompt, tools and turn limit:

    baseline  the Spartacus agent as provided
    task      policy.py answers a task from a verified earlier one when that is safe
    content   content.py folds repeated tool output inside one agent run
    both      the two together

Each task gets its own working directory holding what its INSTRUCTIONS.md describes:
the dataset's env/ files, the task as task.json and, for corpus datasets, the files of
the task's scenario. hidden/ is never copied or read here; only the dataset's own
verify.py reads it. One JSON line per task goes to <out>/<dataset>.<config>.jsonl.
"""

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DATASETS = os.path.join(HERE, "vendor", "Assignment2_COMP_580", "assignment2", "datasets")
sys.path.insert(0, os.environ.get("SPARTACUS_HOME", os.path.join(HERE, "vendor", "Spartacus")))

from spartacus import Harness  # noqa: E402
from spartacus import config as spartacus_config  # noqa: E402
from spartacus import models as spartacus_models  # noqa: E402
from spartacus import provider as spartacus_provider  # noqa: E402
from spartacus import tools as spartacus_tools  # noqa: E402

import content  # noqa: E402
from policy import ReusePolicy  # noqa: E402

MODEL = "gemini-3.5-flash-lite"
REPORTED = ["tickets", "bugs", "docs", "citations", "hosts", "configs", "code", "revisions"]
PROMPT = "Read INSTRUCTIONS.md and follow it: solve the task in task.json and write answer.json."
MAX_TURNS = 40
ATTEMPTS = 6  # tries per task when the model API itself fails, with a growing pause
CONFIGS = {"baseline": (False, False), "task": (True, False),
           "content": (False, True), "both": (True, True)}  # (task reuse, content reuse)
_write_lock = threading.Lock()
_stop = threading.Event()  # set on Ctrl-C or when the API keeps failing; a later run resumes
_slots = threading.BoundedSemaphore(1)  # agent runs in flight; main() sets the size


class Throttle:
    """Space model requests at least 60/rpm seconds apart; rpm 0 means no limit.

    The harness is not modified: the agent's event hook calls ``wait`` before each
    request, and the time spent waiting is reported so it can be left out of timings.
    """

    def __init__(self, rpm=0):
        self.gap = 60.0 / rpm if rpm else 0.0
        self.next_slot = 0.0
        self.lock = threading.Lock()

    def wait(self):
        if not self.gap:
            return 0.0
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.gap
        time.sleep(slot - now)
        return slot - now


THROTTLE = Throttle()


def load_dataset(dataset_dir):
    """Return ``(history, tasks in arrival order)`` from a dataset's env/ directory."""
    env = os.path.join(dataset_dir, "env")
    with open(os.path.join(env, "history.jsonl"), encoding="utf-8") as handle:
        history = [json.loads(line) for line in handle if line.strip()]
    tasks = []
    for name in sorted(os.listdir(os.path.join(env, "incoming"))):
        with open(os.path.join(env, "incoming", name), encoding="utf-8") as handle:
            tasks.append(json.load(handle))
    return history, sorted(tasks, key=lambda task: (task.get("seq", 0), task["tid"]))


def prepare_workdir(dataset_dir, task, workdir):
    """Build the directory INSTRUCTIONS.md describes for one task."""
    env = os.path.join(dataset_dir, "env")
    shutil.rmtree(workdir, ignore_errors=True)
    os.makedirs(workdir)
    for name in os.listdir(env):
        if os.path.isfile(os.path.join(env, name)):
            shutil.copy(os.path.join(env, name), workdir)
    if "scenario" in task:  # corpus datasets: CFG1000 and CFG-1000 are one scenario
        wanted = re.sub(r"[^a-z0-9]", "", task["scenario"].lower())
        for name in os.listdir(os.path.join(env, "scenarios")):
            if re.sub(r"[^a-z0-9]", "", name.lower()) == wanted:
                shutil.copytree(os.path.join(env, "scenarios", name), workdir, dirs_exist_ok=True)
    with open(os.path.join(workdir, "task.json"), "w", encoding="utf-8") as handle:
        json.dump(task, handle, indent=2)


def run_agent(workdir, fold_content):
    """Run the agent in ``workdir`` and return its usage counters."""
    usage = {"model_requests": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0,
             "throttle_seconds": 0.0}

    def on_event(kind, payload):
        if kind == "assistant":
            usage["model_requests"] += 1
            usage["input_tokens"] += payload["usage"]["input"]
            usage["output_tokens"] += payload["usage"]["output"]
            if payload["tool_calls"]:  # another request follows the tool results
                usage["throttle_seconds"] += THROTTLE.wait()
        elif kind == "tool_start":
            usage["tool_calls"] += 1

    folder = content.ContentReuse() if fold_content else None
    extra = folder.wrap(spartacus_tools.core_tools(workdir)) if folder else None
    agent = Harness(workdir, model=MODEL, extra_tools=extra, on_event=on_event,
                    max_turns=MAX_TURNS, enable_subagents=False, persist=False)
    THROTTLE.wait()
    started = time.perf_counter()
    try:
        agent.run(PROMPT)
    finally:
        usage["agent_seconds"] = time.perf_counter() - started - usage["throttle_seconds"]
        usage["transcript"] = agent.messages
        if folder:
            usage["content"] = folder.stats
    return usage


def verify(dataset_dir, tid, answer_path):
    """True when the dataset's own verifier passes the answer file."""
    done = subprocess.run([sys.executable, os.path.join(dataset_dir, "verify.py"),
                           "--tid", tid, "--answer", answer_path], capture_output=True, text=True)
    return done.returncode == 0


def read_answer(path):
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def solve(dataset_dir, task, workdir, policy, fold_content):
    """One task end to end: look up, run the agent if needed, verify. Returns its record."""
    record = {"tid": task["tid"], "reused": False, "model_requests": 0, "tool_calls": 0,
              "input_tokens": 0, "output_tokens": 0, "lookup_seconds": 0.0, "agent_seconds": 0.0}
    answer_path = os.path.join(workdir, "answer.json")
    decision = policy.lookup(task) if policy else None
    if decision:
        record.update(lookup_seconds=decision.seconds, reason=decision.reason,
                      source=decision.source, similarity=round(decision.similarity, 4),
                      estimate=round(decision.estimate, 4))
    if decision and decision.answer is not None:
        os.makedirs(workdir, exist_ok=True)
        with open(answer_path, "w", encoding="utf-8") as handle:
            json.dump(decision.answer, handle)
        record["reused"] = True
    else:
        for attempt in range(ATTEMPTS):
            if _stop.is_set():
                raise RuntimeError("stopped before %s" % task["tid"])
            prepare_workdir(dataset_dir, task, workdir)
            try:
                with _slots:
                    usage = run_agent(workdir, fold_content)
            except Exception as error:  # the model API failed, not the agent: try again
                failure = "%s: %s" % (type(error).__name__, error)
                print("API failure on %s, attempt %d: %s" % (task["tid"], attempt + 1, failure[:300]),
                      flush=True)
                time.sleep(30 * (attempt + 1))
                continue
            with open(workdir + ".transcript.json", "w", encoding="utf-8") as handle:
                json.dump(usage.pop("transcript"), handle)
            record.update(usage)
            break
        else:  # no attempt got through: stop the whole run rather than record a false failure
            _stop.set()
            raise RuntimeError("the model API failed %d times on %s: %s" % (ATTEMPTS, task["tid"], failure))
    record["answer"] = read_answer(answer_path)
    record["passed"] = verify(dataset_dir, task["tid"], answer_path)
    record["seconds"] = record["lookup_seconds"] + record["agent_seconds"]
    return record


def read_records(path):
    """Finished records of an earlier run of the same stream, keyed by task id."""
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as handle:
        records = [json.loads(line) for line in handle if line.strip()]
    return {record["tid"]: record for record in records}


def write_records(path, records):
    with _write_lock, open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def run_stream(dataset_dir, config, out_dir, work_root, limit, pool, threshold=None):
    """Run one dataset under one configuration, resuming from any earlier output."""
    name = os.path.basename(os.path.normpath(dataset_dir))
    task_reuse, fold_content = CONFIGS[config]
    history, tasks = load_dataset(dataset_dir)
    tasks = tasks[:limit] if limit else tasks
    path = os.path.join(out_dir, "%s.%s.jsonl" % (name, config))
    done = read_records(path)

    def one(task, policy=None):
        if task["tid"] not in done:
            workdir = os.path.join(work_root, name, config, task["tid"])
            done[task["tid"]] = solve(dataset_dir, task, workdir, policy, fold_content)
            write_records(path, [done[t["tid"]] for t in tasks if t["tid"] in done])
            print("%-9s %-8s %s %s" % (name, config, task["tid"], _brief(done[task["tid"]])), flush=True)
        return done[task["tid"]]

    if not task_reuse:  # tasks are independent: run them side by side
        return list(pool.map(one, tasks))
    started = time.perf_counter()
    policy = ReusePolicy(history, threshold=threshold)
    index_seconds = time.perf_counter() - started
    with open(path.replace(".jsonl", ".index.json"), "w", encoding="utf-8") as handle:
        json.dump({"index_seconds": index_seconds, "threshold": policy.threshold,
                   "history": len(history)}, handle)
    records = []
    for task in tasks:  # in arrival order: a verified answer can serve a later task
        record = one(task, policy)
        if record["passed"] and not record["reused"]:
            policy.add(task, record["answer"], task["tid"])
        records.append(record)
    return records


def _brief(record):
    how = "reused %s" % record.get("source") if record["reused"] else \
        "%d requests, %d tool calls, %d input tokens" % (
            record["model_requests"], record["tool_calls"], record["input_tokens"])
    return "%s  %s  %.1fs" % ("PASS" if record["passed"] else "FAIL", how, record["seconds"])


def connect():
    """Find the API key, pick the route to the model and check that the model answers.

    A key in the environment or in a .env file beside this script is used. With
    GEMINI_API_KEY the harness calls Google directly. With only OPENROUTER_API_KEY the
    same model is called through OpenRouter over the harness's OpenAI-format route.
    """
    global MODEL
    spartacus_config.load(os.path.join(HERE, ".env"))
    route = "google"
    if not any(os.environ.get(key) for key in spartacus_models.PROVIDERS["gemini"]["keys"]):
        if not os.environ.get("OPENROUTER_API_KEY"):
            sys.exit("no API key: set GEMINI_API_KEY (or OPENROUTER_API_KEY), or put it in %s"
                     % os.path.join(HERE, ".env"))
        spartacus_models.PROVIDERS["openai"]["base"] = "https://openrouter.ai/api/v1"
        os.environ["OPENAI_API_KEY"] = os.environ["OPENROUTER_API_KEY"]
        MODEL, route = "openai:google/" + MODEL, "openrouter"
    try:
        spartacus_provider.complete(MODEL, "", [{"role": "user", "text": "Reply with OK."}])
    except Exception as error:
        sys.exit("the model did not answer, nothing was run: %s" % str(error)[:400])
    return route


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--datasets", nargs="+", default=REPORTED,
                        help="dataset names under --root, or paths to dataset directories")
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--root", default=DATASETS, help="directory holding the datasets")
    parser.add_argument("--out", default=os.path.join(HERE, "results"))
    parser.add_argument("--work", default=os.path.join(HERE, "work"), help="per-task working directories")
    parser.add_argument("--limit", type=int, default=0, help="only the first N tasks of each dataset")
    parser.add_argument("--workers", type=int, default=12, help="agent runs in flight at once")
    parser.add_argument("--rpm", type=float, default=0,
                        help="model requests per minute to stay under (0: no limit)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="fix the task-reuse threshold instead of deriving it from history")
    args = parser.parse_args(argv)
    global _slots
    route = connect()
    os.makedirs(args.out, exist_ok=True)
    THROTTLE.gap = 60.0 / args.rpm if args.rpm else 0.0
    _slots = threading.BoundedSemaphore(args.workers)
    with open(os.path.join(args.out, "run_info.json"), "w", encoding="utf-8") as handle:
        json.dump({"model": MODEL, "route": route, "workers": args.workers, "rpm": args.rpm,
                   "python": platform.python_version(), "machine": platform.platform(),
                   "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, handle)
    streams = [(os.path.join(args.root, name) if os.path.isdir(os.path.join(args.root, name)) else name,
                config) for name in args.datasets for config in args.configs]
    failures = []
    with ThreadPoolExecutor(args.workers) as pool, ThreadPoolExecutor(len(streams)) as outer:
        jobs = [outer.submit(run_stream, dataset_dir, config, args.out, args.work,
                             args.limit, pool, args.threshold) for dataset_dir, config in streams]
        try:
            for job in jobs:
                try:
                    job.result()
                except RuntimeError as error:
                    failures.append(str(error))
        except KeyboardInterrupt:  # let the agent runs in flight finish, start no new ones
            _stop.set()
            pool.shutdown(cancel_futures=True)
            failures.insert(0, "interrupted")
    if failures:
        sys.exit("run stopped, rerun the same command to resume: %s" % failures[0])
    print("all done: results are in %s" % args.out)


if __name__ == "__main__":
    main()
