"""Drop tasks that cannot be trusted: python -m rlsandbox.reward.validate

Reads data/tasks/*.jsonl and writes the usable tasks to data/tasks/validated/, with a
report of what was dropped. Later stages should load the validated files.
"""

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..tasks import SPLITS, Task, load_jsonl, save_jsonl
from .verifier import Verdict, matches, verify

REPEATS = 3  # each run is a new interpreter with its own hash seed, which exposes order-dependent results


def trivial_answer(task: Task) -> str | None:
    """Name a solution that ignores the problem yet passes every case, if there is one."""
    cases = [case.values() for case in task.hidden_cases]
    if all(matches(cases[0][1], expected) for _, expected in cases):
        return "constant answer"
    for position in range(min(len(args) for args, _ in cases)):
        if all(matches(args[position], expected) for args, expected in cases):
            return "returns an argument unchanged"
    return None


def check(task: Task) -> tuple[str | None, Verdict | None]:
    """Return (reason to drop the task or None, verdict of the reference runs)."""
    if reason := trivial_answer(task):
        return reason, None
    count = len(task.hidden_cases)
    verdict = verify(task, task.reference, repeats=REPEATS)
    if verdict.failure:
        return verdict.failure, verdict
    if not verdict.passed:
        for index in range(count):
            runs = {verdict.cases[index + count * r].status for r in range(REPEATS)}
            if len(runs) > 1:
                return "flaky reference", verdict
        return "reference fails", verdict
    if task.files.get("solution.py", "").strip() and verify(task, task.files).passed:
        return "starting files already pass", verdict
    return None, verdict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=Path("data/tasks"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, help="only check this many tasks, spread over all splits, and write nothing")
    args = parser.parse_args()

    tasks = [task for split in SPLITS for task in load_jsonl(args.tasks / f"{split}.jsonl")]
    if args.limit:
        tasks = tasks[:: max(1, len(tasks) // args.limit)]
    started = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        outcomes = list(pool.map(check, tasks))
    elapsed = time.monotonic() - started

    dropped, slowest = [], (0.0, "")
    for task, (reason, verdict) in zip(tasks, outcomes):
        if reason:
            bad = next((c for c in verdict.cases if c.status != "pass"), None) if verdict else None
            dropped.append({"id": task.id, "split": task.split, "reason": reason,
                            "case": f"{bad.status}: {bad.detail}" if bad else "",
                            "expected": task.hidden_cases[0].expected[:200]})
        elif verdict:
            slowest = max(slowest, (max(c.seconds for c in verdict.cases), task.id))
    for item in dropped:
        print(json.dumps(item))
    print(f"checked {len(tasks)} tasks in {elapsed:.0f}s; slowest accepted case {slowest[0]:.2f}s ({slowest[1]})")
    print("dropped:", dict(Counter((d["split"], d["reason"]) for d in dropped)))
    if args.limit:
        return

    out = args.tasks / "validated"
    names = {d["id"] for d in dropped}
    for split in SPLITS:
        kept = [t for t in tasks if t.split == split and t.id not in names]
        save_jsonl(kept, out / f"{split}.jsonl")
        print(f"{split:10s} {len(kept):4d}  {dict(Counter(t.source for t in kept))}")
    (out / "dropped.json").write_text(json.dumps(dropped, indent=1) + "\n")


if __name__ == "__main__":
    main()
