"""Controlled check of what a fold costs the reader: python reading.py

The agent chooses its own tool calls, so two runs of one task rarely read the same
files. Here the reading is fixed instead. For every task of the revisions dataset the
model gets INSTRUCTIONS.md, the task and the read_file output of each revision in
order, and answers in one request with no tools. Only the form of those outputs varies:

    full   every revision as read_file returns it
    fold   the same outputs after content.py

verify.py grades the answers. One JSON line per answer goes to results/reading.jsonl
and the summary table to results/reading.md.
"""

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import analyze
import content
import run

FORMS = ("full", "fold")
ASK = "Reply with the JSON object that belongs in answer.json and nothing else."


def prompt(dataset_dir, task, form):
    """The instructions, the task and every revision's read_file output in one message."""
    workdir = os.path.join(dataset_dir, "env", "scenarios", next(
        name for name in os.listdir(os.path.join(dataset_dir, "env", "scenarios"))
        if re.sub(r"[^a-z0-9]", "", name.lower()) == re.sub(r"[^a-z0-9]", "", task["scenario"].lower())))
    tools = {tool.name: tool for tool in run.spartacus_tools.core_tools(workdir)}
    read_file = tools["read_file"]
    if form == "fold":
        read_file = content.ContentReuse().wrap(tools.values())[0]
    with open(os.path.join(dataset_dir, "env", "INSTRUCTIONS.md"), encoding="utf-8") as handle:
        parts = [handle.read(), "task.json:\n" + json.dumps(task, indent=2)]
    for path in sorted(tools["list_files"].run(pattern="policy/*").split("\n")):
        parts.append("Output of read_file %s:\n%s" % (path, read_file.run(path=path)))
    return "\n\n".join(parts + [ASK])


def answer(dataset_dir, task, form, repeat):
    text = prompt(dataset_dir, task, form)
    run.THROTTLE.wait()
    reply = run.spartacus_provider.complete(run.MODEL, "", [{"role": "user", "text": text}])
    found = re.search(r"\{.*\}", reply["text"], re.S)
    try:
        parsed = json.loads(found.group(0)) if found else None
    except ValueError:
        parsed = None
    return {"tid": task["tid"], "form": form, "repeat": repeat, "kind": task["kind"], "answer": parsed,
            "passed": parsed is not None and analyze.grade(dataset_dir, task["tid"], parsed),
            "prompt_chars": len(text), "input_tokens": reply["usage"]["input"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--rpm", type=float, default=0)
    parser.add_argument("--out", default=os.path.join(run.HERE, "results", "reading.jsonl"))
    args = parser.parse_args(argv)
    run.connect()
    run.THROTTLE.gap = 60.0 / args.rpm if args.rpm else 0.0
    dataset_dir = os.path.join(run.DATASETS, "revisions")
    _, tasks = run.load_dataset(dataset_dir)
    done = []
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as handle:
            done = [json.loads(line) for line in handle if line.strip()]
    have = {(r["tid"], r["form"], r["repeat"]) for r in done}
    jobs = [(task, form, repeat) for repeat in range(args.repeats) for task in tasks for form in FORMS
            if (task["tid"], form, repeat) not in have]
    with ThreadPoolExecutor(4) as pool, open(args.out, "a", encoding="utf-8") as handle:
        for record in pool.map(lambda job: answer(dataset_dir, *job), jobs):
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            done.append(record)
    lines = ["| form of the revisions | answers | passed | input tokens per answer |", "|---|---:|---:|---:|"]
    for form in FORMS:
        rows = [r for r in done if r["form"] == form]
        if rows:
            lines.append("| %s | %d | %d (%.0f%%) | %d |" % (
                form, len(rows), sum(r["passed"] for r in rows),
                100.0 * sum(r["passed"] for r in rows) / len(rows), sum(r["input_tokens"] for r in rows) / len(rows)))
    with open(os.path.splitext(args.out)[0] + ".md", "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
