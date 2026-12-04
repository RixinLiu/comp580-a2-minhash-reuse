"""Tables and figures for the report, computed from the records run.py wrote.

    python analyze.py            # results/summary.md and the figures in report/figures
    python analyze.py --sweep    # first replay the task streams over a grid of thresholds

The threshold sweep makes no model calls. It replays each stream in arrival order: a
task the policy declines takes the baseline agent's recorded answer, verdict and cost,
a reused answer is graded by the dataset's verify.py, and verified answers are indexed
as in the real run. hidden/ is read only by verify.py.
"""

import argparse
import json
import os
import tempfile

import content
import run
from policy import ReusePolicy

CONFIGS = ["baseline", "task", "content", "both"]
METRICS = ["model_requests", "tool_calls", "input_tokens", "seconds"]
GRID = [round(0.05 * step, 2) for step in range(0, 21)]
VARIANTS = {"fields + exact Jaccard": dict(validate=True, exact=True),
            "fields + MinHash estimate": dict(validate=True, exact=False),
            "similarity only": dict(validate=False, exact=True)}


def load(results, dataset, config):
    path = os.path.join(results, "%s.%s.jsonl" % (dataset, config))
    return list(run.read_records(path).values())


def summarise(records):
    """Totals over one stream; reuse and overhead columns are zero where unused."""
    row = {metric: sum(r[metric] for r in records) for metric in METRICS}
    row.update(tasks=len(records), passed=sum(r["passed"] for r in records),
               reused=sum(r["reused"] for r in records),
               wrong_reuse=sum(r["reused"] and not r["passed"] for r in records),
               lookup_seconds=sum(r["lookup_seconds"] for r in records),
               content_seconds=sum(r.get("content", {}).get("seconds", 0) for r in records),
               folded=sum(r.get("content", {}).get("folded", 0) for r in records),
               outputs=sum(r.get("content", {}).get("outputs", 0) for r in records),
               chars_in=sum(r.get("content", {}).get("chars_in", 0) for r in records),
               chars_out=sum(r.get("content", {}).get("chars_out", 0) for r in records))
    return row


def summary_table(results, datasets):
    """Markdown: one row per dataset and configuration, with change against the baseline."""
    lines = ["| dataset | config | tasks | accuracy | reused (wrong) | requests | tool calls "
             "| input tokens | time (s) | overhead (s) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    table = {}
    for dataset in list(datasets) + ["ALL"]:
        for config in CONFIGS:
            records = [r for d in (datasets if dataset == "ALL" else [dataset]) for r in load(results, d, config)]
            if not records:
                continue
            row = table[dataset, config] = summarise(records)
            base = table.get((dataset, "baseline"), row)

            def cell(metric, fmt="%d", unit=1):
                change = 100.0 * (row[metric] - base[metric]) / base[metric] if base[metric] else 0.0
                return (fmt % (row[metric] / unit)) + ("" if config == "baseline" else " (%+.0f%%)" % change)

            indexes = [os.path.join(results, "%s.%s.index.json" % (d, config))
                       for d in (datasets if dataset == "ALL" else [dataset])]
            build = sum(json.load(open(index))["index_seconds"] for index in indexes if os.path.exists(index))
            row["overhead"] = build + row["lookup_seconds"] + row["content_seconds"]
            lines.append("| %s | %s | %d | %.1f%% | %d (%d) | %s | %s | %s | %s | %.2f |" % (
                dataset, config, row["tasks"], 100.0 * row["passed"] / row["tasks"], row["reused"],
                row["wrong_reuse"], cell("model_requests"), cell("tool_calls"), cell("input_tokens", "%.2fM", 1e6),
                cell("seconds", "%.0f"), row["overhead"]))
    return "\n".join(lines), table


def content_table(results, datasets):
    """Markdown: runs with folding against runs without, on the tasks the agent ran in all four.

    Each such task has two runs without folding (baseline, task) and two with it
    (content, both), which gives a paired comparison and a measure of run-to-run noise:
    the two runs without folding are the same agent on the same task.
    """
    lines = ["| dataset | tasks | tokens: task vs baseline | tokens: folded vs plain | passed: plain | passed: folded "
             "| outputs folded | chars saved | runs with a fold, passed: plain vs folded |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for dataset in datasets:
        runs = {config: run.read_records(os.path.join(results, "%s.%s.jsonl" % (dataset, config)))
                for config in CONFIGS}
        if not all(runs.values()):
            continue
        tids = [t for t in runs["baseline"] if not runs["task"][t]["reused"] and not runs["both"][t]["reused"]]
        total = lambda configs, field: sum(runs[c][t][field] for c in configs for t in tids)
        layer = lambda field: sum(runs[c][t]["content"][field] for c in ("content", "both") for t in tids)
        pairs = [(runs[plain][t], runs[folded][t]) for plain, folded in (("baseline", "content"), ("task", "both"))
                 for t in tids if runs[folded][t]["content"]["folded"]]
        lines.append("| %s | %d | %+.0f%% | %+.0f%% | %d/%d | %d/%d | %d/%d | %.1f%% | %d vs %d of %d |" % (
            dataset, len(tids),
            100.0 * (total(["task"], "input_tokens") / total(["baseline"], "input_tokens") - 1),
            100.0 * (total(["content", "both"], "input_tokens") / total(["baseline", "task"], "input_tokens") - 1),
            total(["baseline", "task"], "passed"), 2 * len(tids), total(["content", "both"], "passed"), 2 * len(tids),
            layer("folded"), layer("outputs"), 100.0 * (1 - layer("chars_out") / layer("chars_in")),
            sum(p["passed"] for p, _ in pairs), sum(f["passed"] for _, f in pairs), len(pairs)))
    return "\n".join(lines)


def grade(dataset_dir, tid, answer):
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
        json.dump(answer, handle)
    try:
        return run.verify(dataset_dir, tid, handle.name)
    finally:
        os.unlink(handle.name)


def sweep(results, root, datasets):
    """Replay every stream for each threshold and variant; returns one row per replay."""
    rows = []
    for dataset in datasets:
        dataset_dir = os.path.join(root, dataset)
        history, tasks = run.load_dataset(dataset_dir)
        baseline = run.read_records(os.path.join(results, "%s.baseline.jsonl" % dataset))
        graded = {}  # (tid, answer) -> verdict, so each distinct reuse is verified once
        for variant, switches in VARIANTS.items():
            for threshold in GRID:
                policy = ReusePolicy(history, threshold=threshold, **switches)
                row = dict(dataset=dataset, variant=variant, threshold=threshold, tasks=len(tasks),
                           reused=0, wrong_reuse=0, passed=0, input_tokens=0)
                for task in tasks:
                    decision, record = policy.lookup(task), baseline.get(task["tid"])
                    if decision.answer is not None:
                        key = (task["tid"], json.dumps(decision.answer, sort_keys=True))
                        if key not in graded:
                            graded[key] = grade(dataset_dir, task["tid"], decision.answer)
                        row["reused"] += 1
                        row["passed"] += graded[key]
                        row["wrong_reuse"] += not graded[key]
                    elif record:
                        row["passed"] += record["passed"]
                        row["input_tokens"] += record["input_tokens"]
                        if record["passed"]:
                            policy.add(task, record["answer"], task["tid"])
                rows.append(row)
        print("sweep done:", dataset, flush=True)
    return rows


def fold_table(root, datasets):
    """Markdown: what the content layer does when every file of a scenario is read in turn.

    No model is involved: each scenario's files go through read_file and the content
    layer in listing order, which is the most repetition an agent could meet.
    """
    lines = ["| dataset | files read | folded | characters in | characters out | saved | overhead per file (ms) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for dataset in datasets:
        scenarios = os.path.join(root, dataset, "env", "scenarios")
        if not os.path.isdir(scenarios):
            continue
        total = {"outputs": 0, "folded": 0, "chars_in": 0, "chars_out": 0, "seconds": 0.0}
        for scenario in sorted(os.listdir(scenarios)):
            workdir = os.path.join(scenarios, scenario)
            tools = {tool.name: tool for tool in run.spartacus_tools.core_tools(workdir)}
            layer = content.ContentReuse()
            read_file = layer.wrap(tools.values())[0]
            for path in tools["list_files"].run().split("\n"):
                read_file.run(path=path)
            for key in total:
                total[key] += layer.stats[key]
        lines.append("| %s | %d | %d | %d | %d | %.0f%% | %.1f |" % (
            dataset, total["outputs"], total["folded"], total["chars_in"], total["chars_out"],
            100.0 * (1 - total["chars_out"] / total["chars_in"]), 1000.0 * total["seconds"] / total["outputs"]))
    return "\n".join(lines)


def figures(table, sweep_rows, datasets, out_dir, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    colors = {"baseline": "#7f7f7f", "task": "#1f77b4", "content": "#ff7f0e", "both": "#2ca02c"}
    have = [d for d in datasets if (d, "baseline") in table]

    # 1. Cost of each configuration relative to the baseline, per dataset.
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for axis, metric in zip(axes, METRICS):
        for offset, config in enumerate(CONFIGS[1:]):
            values = [100.0 * table[d, config][metric] / table[d, "baseline"][metric]
                      if (d, config) in table else 0 for d in have]
            axis.bar([i + 0.27 * (offset - 1) for i in range(len(have))], values, 0.27,
                     color=colors[config], label=config)
        axis.axhline(100, color=colors["baseline"], linewidth=1, linestyle="--")
        axis.set_xticks(range(len(have)))
        axis.set_xticklabels(have, rotation=45, ha="right")
        axis.set_title(metric.replace("_", " ") + " (% of baseline)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "cost_by_dataset.png"), dpi=160)

    # 2. Efficiency against correctness: one point per dataset and configuration.
    fig, axis = plt.subplots(figsize=(6.4, 4.4))
    for config in CONFIGS[1:]:
        points = [(100.0 * (1 - table[d, config]["input_tokens"] / table[d, "baseline"]["input_tokens"]),
                   100.0 * (table[d, config]["passed"] - table[d, "baseline"]["passed"]) / table[d, config]["tasks"], d)
                  for d in have if (d, config) in table]
        axis.scatter([p[0] for p in points], [p[1] for p in points], color=colors[config], label=config)
        for x, y, name in points:
            axis.annotate(name, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    axis.axhline(0, color="#7f7f7f", linewidth=1, linestyle="--")
    axis.set_xlabel("input tokens saved against baseline (%)")
    axis.set_ylabel("accuracy change against baseline (points)")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "efficiency_vs_correctness.png"), dpi=160)

    # 3. MinHash overhead against the agent time it removed.
    fig, axis = plt.subplots(figsize=(7.2, 3.8))
    for offset, (label, pick) in enumerate([
            ("MinHash overhead, both layers (s)", lambda d: table[d, "both"]["overhead"]),
            ("time saved against baseline (s)",
             lambda d: max(table[d, "baseline"]["seconds"] - table[d, "both"]["seconds"], 0.01))]):
        usable = [d for d in have if (d, "both") in table]
        axis.bar([i + 0.4 * (offset - 0.5) for i in range(len(usable))], [pick(d) for d in usable], 0.4, label=label)
        axis.set_xticks(range(len(usable)))
        axis.set_xticklabels(usable, rotation=45, ha="right")
    axis.set_yscale("log")
    axis.set_ylabel("seconds per dataset (log scale)")
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "overhead_vs_savings.png"), dpi=160)

    # 4. The MinHash estimate against the exact Jaccard similarity it estimates.
    pairs = [(r["similarity"], r["estimate"]) for d in have for r in load(results, d, "task") if r.get("source")]
    if pairs:
        fig, axis = plt.subplots(figsize=(4.6, 4.4))
        axis.scatter([p[0] for p in pairs], [p[1] for p in pairs], s=10, alpha=0.6)
        axis.plot([0, 1], [0, 1], color="#7f7f7f", linewidth=1, linestyle="--")
        axis.set_xlabel("exact Jaccard similarity to the closest record")
        axis.set_ylabel("MinHash estimate (128 hash functions)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "estimate_vs_exact.png"), dpi=160)

    # 5. The similarity threshold: tasks reused and wrong answers reused; the dashed
    #    line is the threshold the policy derived from the history.
    swept = [d for d in datasets if any(r["dataset"] == d for r in sweep_rows)]
    if swept:
        columns = 4
        blocks = -(-len(swept) // columns)
        fig, axes = plt.subplots(2 * blocks, columns, figsize=(3.3 * columns, 3.3 * blocks), sharex=True, squeeze=False)
        for position, dataset in enumerate(swept):
            upper, lower = axes[2 * (position // columns)][position % columns], axes[2 * (position // columns) + 1][position % columns]
            for variant in VARIANTS:
                rows = [r for r in sweep_rows if r["dataset"] == dataset and r["variant"] == variant]
                upper.plot([r["threshold"] for r in rows], [r["reused"] for r in rows], label=variant)
                lower.plot([r["threshold"] for r in rows], [r["wrong_reuse"] for r in rows], label=variant)
            index = os.path.join(results, "%s.task.index.json" % dataset)
            if os.path.exists(index):
                for axis in (upper, lower):
                    axis.axvline(json.load(open(index))["threshold"], color="#7f7f7f", linewidth=1, linestyle="--")
            upper.set_title(dataset)
            lower.set_xlabel("similarity threshold")
            if position % columns == 0:
                upper.set_ylabel("tasks reused")
                lower.set_ylabel("wrong answers reused")
        axes[0][0].legend(frameon=False, fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "threshold.png"), dpi=160)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--results", default=os.path.join(run.HERE, "results"))
    parser.add_argument("--root", default=run.DATASETS)
    parser.add_argument("--datasets", nargs="+", default=["tickets", "bugs", "docs", "citations",
                                                          "hosts", "configs", "code", "revisions"])
    parser.add_argument("--sweep", action="store_true", help="recompute the threshold sweep")
    parser.add_argument("--figures", default=os.path.join(run.HERE, "report", "figures"))
    args = parser.parse_args(argv)
    text, table = summary_table(args.results, args.datasets)
    with open(os.path.join(args.results, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write(text + "\n")
    print(text)
    sweep_path = os.path.join(args.results, "sweep.json")
    if args.sweep:
        with open(sweep_path, "w", encoding="utf-8") as handle:
            json.dump(sweep(args.results, args.root, args.datasets), handle, indent=1)
    sweep_rows = json.load(open(sweep_path)) if os.path.exists(sweep_path) else []
    folds = fold_table(args.root, ["hosts", "configs", "code", "revisions", "threads", "logs"])
    with open(os.path.join(args.results, "folding.md"), "w", encoding="utf-8") as handle:
        handle.write(folds + "\n")
    print(folds)
    paired = content_table(args.results, args.datasets)
    with open(os.path.join(args.results, "content_effect.md"), "w", encoding="utf-8") as handle:
        handle.write(paired + "\n")
    print(paired)
    figures(table, sweep_rows, args.datasets, args.figures, args.results)


if __name__ == "__main__":
    main()
