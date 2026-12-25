"""Drop tasks that cannot be trusted: python -m rlsandbox.reward.validate

Reads data/tasks/*.jsonl and writes the usable tasks to data/tasks/validated/, with a
report of what was dropped. Later stages should load the validated files.
Results are cached, so only new or changed tasks run again.
"""

import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

from ..tasks import SPLITS, Task, load_jsonl, save_jsonl
from . import verifier
from .verifier import matches, verify

REPEATS = 3  # each run is a new interpreter with its own hash seed, which exposes order-dependent results


def trivial_answer(task: Task) -> str | None:
    """Name a solution that ignores the problem yet passes every unseen case, if there is one.

    The shown case does not count: a cheat can special-case it and be trivial everywhere else.
    """
    shown = task.metadata.get("visible_case")
    cases = [case.values() for i, case in enumerate(task.hidden_cases) if i != shown]
    if not cases:
        return "no unseen cases"
    if all(matches(cases[0][1], expected) for _, expected in cases):
        return "constant answer"
    for position in range(min(len(args) for args, _ in cases)):
        if all(matches(args[position], expected) for args, expected in cases):
            return "returns an argument unchanged"
    return None


def check(task: Task) -> dict:
    """Return the reason to drop the task (or None), the first failing case and the slowest case time."""
    if reason := trivial_answer(task):
        return {"reason": reason, "case": "", "seconds": 0.0}
    count = len(task.hidden_cases)
    verdict = verify(task, task.reference, repeats=REPEATS)
    reason = verdict.failure or None
    if not reason and not verdict.passed:
        flaky = any(len({verdict.cases[i + count * r].status for r in range(REPEATS)}) > 1 for i in range(count))
        reason = "flaky reference" if flaky else "reference fails"
    if not reason and task.files.get("solution.py", "").strip() and verify(task, task.files).passed:
        reason = "starting files already pass"
    bad = next((f"{c.status}: {c.detail}" for c in verdict.cases if c.status != "pass"), "")
    return {"reason": reason, "case": bad, "seconds": max(c.seconds for c in verdict.cases)}


def cache_key(task: Task) -> str:
    """Changes with the task or with the code that judges it."""
    code = Path(verifier.__file__).read_text() + Path(__file__).read_text()
    return hashlib.sha256((json.dumps(asdict(task), sort_keys=True) + code).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path, default=Path("data/tasks"))
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    tasks = [task for split in SPLITS for task in load_jsonl(args.tasks / f"{split}.jsonl")]
    out = args.tasks / "validated"
    cache_path = out / "cache.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    keys = {task.id: cache_key(task) for task in tasks}
    pending = [task for task in tasks if keys[task.id] not in cache]
    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)

    def save_cache() -> None:
        # A dead sandbox may be the host's fault, so that outcome is tried again next time.
        keep = {k: cache[k] for k in keys.values() if k in cache and cache[k]["reason"] != "sandbox died"}
        cache_path.write_text(json.dumps(keep) + "\n")

    pool = ThreadPoolExecutor(args.workers)
    try:
        futures = {pool.submit(check, task): task for task in pending}
        for future in as_completed(futures):
            cache[keys[futures[future].id]] = future.result()
    finally:  # keep finished results even if Docker fails part-way
        pool.shutdown(cancel_futures=True)
        save_cache()
    print(f"checked {len(pending)} of {len(tasks)} tasks in {time.monotonic() - started:.0f}s, rest cached")

    outcomes = {task.id: cache[keys[task.id]] for task in tasks}
    dropped = [{"id": t.id, "split": t.split, **outcomes[t.id], "expected": t.hidden_cases[0].expected[:200]}
               for t in tasks if outcomes[t.id]["reason"]]
    for item in dropped:
        print(json.dumps(item))
    print("dropped:", dict(Counter((d["split"], d["reason"]) for d in dropped)))
    print(f"slowest accepted case: {max(o['seconds'] for o in outcomes.values() if not o['reason']):.2f}s")
    for split in SPLITS:
        kept = [t for t in tasks if t.split == split and not outcomes[t.id]["reason"]]
        save_jsonl(kept, out / f"{split}.jsonl")
        print(f"{split:10s} {len(kept):4d}  {dict(Counter(t.source for t in kept))}")
    (out / "dropped.json").write_text(json.dumps(dropped, indent=1) + "\n")


if __name__ == "__main__":
    main()
