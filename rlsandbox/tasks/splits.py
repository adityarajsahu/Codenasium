"""Keep duplicate tasks from crossing splits."""

import ast
import re

from .schema import Task

# Held-out sets claim a duplicate first, so the copy that gets dropped is the training one.
PRIORITY = {"test": 0, "validation": 1, "train": 2}


def fingerprints(task: Task) -> set[tuple[str, str]]:
    """Two tasks are duplicates if they share a normalised prompt or the same solution code."""
    words = " ".join(re.findall(r"[a-z0-9]+", task.prompt.lower()))
    # The kind keeps a toy "write" task and its "fix" twin apart; they share a solution and a split.
    kind = task.metadata.get("kind", "")
    code = ast.dump(ast.parse(task.reference["solution.py"]))
    return {("prompt", words), ("code", f"{kind}:{code}")}


def deduplicate(tasks: list[Task]) -> list[Task]:
    """Drop duplicates, keeping the held-out copy. Original order is preserved."""
    seen: set[tuple[str, str]] = set()
    kept = set()
    for task in sorted(tasks, key=lambda t: PRIORITY[t.split]):
        prints = fingerprints(task)
        if not prints & seen:
            kept.add(task.id)
        seen |= prints
    return [t for t in tasks if t.id in kept]
