"""Measure sandbox latency and host memory: python experiments/sandbox_capacity.py 1 16 64"""

import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from rlsandbox.sandbox import DockerSandbox


def available_mb() -> float:
    with open("/proc/meminfo") as handle:
        return next(int(line.split()[1]) for line in handle if line.startswith("MemAvailable")) / 1024


def timed(function, *args):
    started = time.perf_counter()
    result = function(*args)
    return time.perf_counter() - started, result


files = {"solution.py": "def f(x):\n    return x + 1\n",
         "test_solution.py": "from solution import f\nassert f(1) == 2\nprint('ok')\n"}

for count in [int(a) for a in sys.argv[1:]] or [1, 16, 64]:
    before = available_mb()
    boxes = [DockerSandbox(files) for _ in range(count)]
    with ThreadPoolExecutor(count) as pool:
        try:
            wall, starts = timed(lambda: list(pool.map(lambda b: timed(b.__enter__)[0], boxes)))
            time.sleep(1)
            used = before - available_mb()
            run_wall, runs = timed(lambda: list(pool.map(lambda b: timed(b.run, "python3 test_solution.py"), boxes)))
            passed = sum(r.exit_code == 0 for _, r in runs)
            latencies = [t for t, _ in runs]
        finally:
            close_wall, _ = timed(lambda: list(pool.map(lambda b: b.close(), boxes)))
    print(f"n={count:3d} start: all={wall:.1f}s median={statistics.median(starts):.1f}s | "
          f"test run: all={run_wall:.1f}s median={statistics.median(latencies):.2f}s max={max(latencies):.2f}s "
          f"passed={passed}/{count} | close={close_wall:.1f}s | RAM per sandbox={used / count:.0f} MB")
