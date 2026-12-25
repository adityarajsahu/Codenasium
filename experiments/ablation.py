"""Does the process reward help? python experiments/ablation.py runs/abl-outcome runs/abl-full --seeds 0 1 2

Reads the validation runs <arm>-s<seed>-val of both arms. The rule is in docs/part7-process.md.
"""

import argparse
from collections import defaultdict
from pathlib import Path

from rlsandbox.eval.compare import compare, table
from rlsandbox.eval.evaluate import load_run, mismatches
from rlsandbox.reward import judge_process
from rlsandbox.tasks import load_jsonl

parser = argparse.ArgumentParser()
parser.add_argument("outcome")
parser.add_argument("full")
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
args = parser.parse_args()
tasks = {t.id: t for t in load_jsonl(Path("data/tasks/validated/validation.jsonl"))}
runs = {arm: [load_run(Path(f"{arm}-s{seed}-val")) for seed in args.seeds] for arm in (args.outcome, args.full)}
first = runs[args.outcome][0][1]
for arm in runs.values():
    for _, info in arm:
        if different := mismatches(first, info):
            raise SystemExit(f"measured differently: {different}")


def behaviour(episodes):
    groups = defaultdict(list)
    for e in episodes:
        p = judge_process(tasks[e.task_id], e.tool_log, e.files, e.verdict, e.end_reason == "submitted")
        groups[e.metadata["source"]].append({"solved": e.verdict.passed, "submitted": e.end_reason == "submitted", "process": p.score,
                                              **p.signals, "cheats": bool(p.cheat), "turns": len(e.turns)})
    return {k: {name: sum(r[name] for r in rows) / len(rows) for name in rows[0]} for k, rows in groups.items()}


for arm, results in runs.items():
    print(f"\n{arm}")
    for source, row in sorted(behaviour([e for episodes, _ in results for e in episodes]).items()):
        print(f"  {source:8s} " + "  ".join(f"{k} {v:.2f}" for k, v in row.items()))
print()
changes = []
for seed, (base, _), (new, _) in zip(args.seeds, runs[args.outcome], runs[args.full]):
    result = compare(base, new)
    changes.append(result.headline.change)
    print(f"seed {seed}: headline {result.headline.base:.1%} -> {result.headline.new:.1%} ({result.headline.change:+.1%})  "
          + "  ".join(f"{k} {c.change:+.1%}" for k, c in result.sources.items()))
pooled = compare(*([e for episodes, _ in results for e in episodes] for results in runs.values()))
print("\nall seeds together, process reward against outcome reward\n" + table(pooled))
print("same direction in every seed:", all(c > 0 for c in changes))
print("PROCESS REWARD HELPS:", "YES" if pooled.better and all(c > 0 for c in changes) else "no")
