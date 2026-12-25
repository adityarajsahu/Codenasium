"""Measure verification of many finished attempts at once: python experiments/verifier_capacity.py 16 64

One in eight attempts loops forever, as bad attempts will during training.
"""

import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rlsandbox.reward import verify
from rlsandbox.tasks import load_jsonl

tasks = load_jsonl(Path("data/tasks/validated/train.jsonl"))


def attempt(index: int, task):
    loops = index % 8 == 7
    source = f"def {task.entrypoint}(*args):\n    while True: pass\n" if loops else task.reference["solution.py"]
    started = time.perf_counter()
    verdict = verify(task, {"solution.py": source})
    slowest = max(c.seconds for c in verdict.cases)
    return loops, verdict.passed, time.perf_counter() - started, slowest


for count in [int(a) for a in sys.argv[1:]] or [16, 64]:
    batch = tasks[:: len(tasks) // count][:count]
    started = time.perf_counter()
    with ThreadPoolExecutor(count) as pool:
        results = list(pool.map(attempt, range(count), batch))
    wall = time.perf_counter() - started
    good = [r for r in results if not r[0]]
    print(f"n={count:3d} all={wall:.1f}s | references passed {sum(r[1] for r in good)}/{len(good)}, "
          f"median {statistics.median(r[2] for r in good):.1f}s, slowest case {max(r[3] for r in good):.2f}s | "
          f"loops passed {sum(r[1] for r in results if r[0])}/{count - len(good)}")
