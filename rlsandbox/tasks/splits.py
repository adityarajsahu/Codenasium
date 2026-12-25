"""Keep duplicate tasks from crossing splits."""

import ast
import builtins
import re

from .schema import Task

# Held-out sets claim a duplicate first, so the copy that gets dropped is the training one.
PRIORITY = {"test": 0, "validation": 1, "train": 2}

# Same problem as a HumanEval+ task (23 and 13) but solved differently; found by comparing descriptions.
SAME_PROBLEM_AS_HELD_OUT = {"mbpp/813", "mbpp/687"}


class _Rename(ast.NodeTransformer):
    """Replace every name the code defines, so that only its structure is compared."""

    def __init__(self) -> None:
        self.names: dict[str, str] = {}

    def _new(self, name: str) -> str:
        return self.names.setdefault(name, f"v{len(self.names)}")

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = self._new(node.name)
        node.returns = None
        if len(node.body) > 1 and ast.get_docstring(node) is not None:
            node.body = node.body[1:]
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg, node.annotation = self._new(node.arg), None
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if not hasattr(builtins, node.id):
            node.id = self._new(node.id)
        return node


def fingerprints(task: Task) -> set[tuple[str, str]]:
    """Two tasks are duplicates if they share a normalised prompt or the same solution up to renaming.

    Files besides solution.py and the test are part of the problem: with another number in notes.txt it is another task.
    """
    words = " ".join(re.findall(r"[a-z0-9]+", task.prompt.lower()))
    tree = ast.parse(task.reference["solution.py"])
    tree.body = [node for node in tree.body if not isinstance(node, (ast.Import, ast.ImportFrom))]
    others = "".join(text for name, text in sorted(task.files.items()) if name not in ("solution.py", "test_solution.py"))
    return {("prompt", words), ("code", ast.dump(_Rename().visit(tree)) + others)}


def deduplicate(tasks: list[Task]) -> list[Task]:
    """Drop duplicates, keeping the held-out copy. Original order is preserved.

    A toy "write" task and its "fix" twin share a solution and always share a split, so both stay.
    """
    seen: dict[tuple[str, str], set[tuple[str, str]]] = {}
    kept = set()
    for task in sorted(tasks, key=lambda t: PRIORITY[t.split]):
        if task.id in SAME_PROBLEM_AS_HELD_OUT:
            continue
        kind = task.metadata.get("kind", "")
        prints = fingerprints(task)
        earlier = set().union(*(seen.get(p, set()) for p in prints))
        if all(split == task.split and kind and other and other != kind for split, other in earlier):
            kept.add(task.id)
            for p in prints:
                seen.setdefault(p, set()).add((task.split, kind))
    return [t for t in tasks if t.id in kept]
