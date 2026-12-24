"""MBPP loader (CC-BY-4.0), using the dataset's own train/validation/test splits."""

import ast

from .schema import Case, Task

DATASET = "google-research-datasets/mbpp"


def parse_assert(source: str) -> tuple[str, Case]:
    """Turn `assert f(<literals>) == <literal>` into (f, Case); raise ValueError otherwise."""
    try:
        (statement,) = ast.parse(source.strip()).body
        compare = statement.test
        call = compare.left
        (operator,), (expected,) = compare.ops, compare.comparators
        if not isinstance(operator, (ast.Eq, ast.Is)) or call.keywords:
            raise ValueError
        args = tuple(ast.literal_eval(a) for a in call.args)
        return call.func.id, Case.of(args, ast.literal_eval(expected))
    except (AttributeError, SyntaxError, TypeError, ValueError) as error:
        raise ValueError(f"unsupported assert: {source!r}") from error


def convert(row: dict, split: str) -> Task:
    """Convert one MBPP row; raise ValueError if it cannot be checked from literals."""
    if row["test_setup_code"].strip():
        raise ValueError("needs setup code")
    asserts = [*row["test_list"], *row["challenge_test_list"]]
    if not asserts:
        raise ValueError("no tests")
    parsed = [parse_assert(a) for a in asserts]
    names = {name for name, _ in parsed}
    if len(names) != 1:
        raise ValueError("tests call more than one function")
    entrypoint = names.pop()
    visible = asserts[0].strip()
    task = Task(
        id=f"mbpp/{row['task_id']}",
        source="mbpp",
        split=split,
        prompt=f"{row['text'].strip()}\nPut the function `{entrypoint}` in solution.py.",
        entrypoint=entrypoint,
        files={
            "solution.py": "",
            "test_solution.py": f"from solution import {entrypoint}\n\n{visible}\nprint('ok')\n",
        },
        hidden_cases=[case for _, case in parsed],
        reference={"solution.py": row["code"].replace("\r\n", "\n") + "\n"},
        # Usually only three checks, so a pass is weaker evidence than on larger test suites.
        metadata={"licence": "CC-BY-4.0", "cases": len(parsed)},
    )
    try:
        task.validate()
    except SyntaxError as error:
        raise ValueError("reference does not parse") from error
    return task


def load() -> tuple[list[Task], dict[str, int]]:
    """Download MBPP and return (tasks, count of skipped rows per split)."""
    from datasets import load_dataset

    data = load_dataset(DATASET, "full")
    tasks, skipped = [], {}
    for split in ("train", "validation", "test"):
        for row in data[split]:
            try:
                tasks.append(convert(row, split))
            except ValueError:
                skipped[split] = skipped.get(split, 0) + 1
    return tasks, skipped
