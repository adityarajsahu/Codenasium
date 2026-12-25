"""The training reward for the result of an attempt: R = 0.6 * solved + 0.2 * progress.

Progress is the share of hidden cases gained over the starting files. A buggy starting file often
passes a few cases, and leaving it untouched must not pay. (The remaining 0.2 of the planned reward
is for process and comes later.)
"""

from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

from ..tasks import Task
from .verifier import Verdict, verify

SOLVED, PROGRESS = 0.6, 0.2


def starting_fractions(tasks: Iterable[Task], workers: int = 8) -> dict[str, float]:
    """What each task's untouched files already score."""
    tasks = list(tasks)
    with ThreadPoolExecutor(workers) as pool:
        verdicts = list(pool.map(lambda task: verify(task, task.files), tasks))
    for task, verdict in zip(tasks, verdicts):
        if verdict.failure:
            raise RuntimeError(f"{task.id}: the starting files could not be scored: {verdict.failure}")
    return {task.id: verdict.fraction for task, verdict in zip(tasks, verdicts)}


def outcome_reward(verdict: Verdict, start: float) -> float:
    """`start` is the fraction the starting files score. Making things worse counts as no progress."""
    progress = max(0.0, verdict.fraction - start) / (1 - start) if start < 1 else 0.0
    return SOLVED * verdict.passed + PROGRESS * progress
