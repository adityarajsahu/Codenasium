"""HumanEval+ loader (Apache-2.0), held out: only ever part of the test split.

Its test code is parsed, never run. Tasks have up to about 1100 cases; a fixed random
subset is kept, so scores are not comparable with published HumanEval+ results.
"""

import ast
import random

from .schema import Case, Task

DATASET = "evalplus/humanevalplus"
CASES_PER_TASK = 30
MAX_CASE_CHARS = 5_000
PLAIN_CHECK = "assertion(candidate(*inp), exp, 0)"


def parse_cases(source: str) -> list[Case]:
    """Read the inputs and results lists out of a `check` function; ValueError if it checks anything else."""
    try:
        check = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "check")
        lists = {s.targets[0].id: s.value for s in check.body if isinstance(s, ast.Assign)}
        inputs, results = (ast.literal_eval(lists[name]) for name in ("inputs", "results"))
        loop = check.body[-1]
        plain = isinstance(loop, ast.For) and [ast.unparse(s) for s in loop.body] == [PLAIN_CHECK]
    except (StopIteration, KeyError, AttributeError, SyntaxError, TypeError, ValueError) as error:
        raise ValueError("tests are not plain literals") from error
    if not plain or len(inputs) != len(results):
        raise ValueError("needs a custom check")
    return [Case.of(tuple(args), expected) for args, expected in zip(inputs, results)]


def convert(row: dict) -> Task:
    cases = [c for c in parse_cases(row["test"]) if len(c.args) + len(c.expected) <= MAX_CASE_CHARS]
    if len(cases) < 2:
        raise ValueError("too few usable cases")
    # The first case comes from the original benchmark and is the one shown to the model.
    rest = random.Random(row["task_id"]).sample(cases[1:], min(CASES_PER_TASK, len(cases)) - 1)
    cases = [cases[0], *rest]
    name = row["entry_point"]
    args, expected = cases[0].values()
    call = f"{name}({', '.join(map(repr, args))})"
    task = Task(
        id=f"humaneval/{row['task_id'].split('/')[1]}",
        source="humaneval",
        split="test",
        prompt=f"Complete the function `{name}` in solution.py. Its docstring says what it should do.",
        entrypoint=name,
        files={
            "solution.py": row["prompt"].rstrip() + "\n    pass\n",
            "test_solution.py": f"from solution import {name}\n\nassert {call} == {expected!r}\nprint('ok')\n",
        },
        hidden_cases=cases,
        reference={"solution.py": row["prompt"] + row["canonical_solution"]},
        metadata={"licence": "Apache-2.0", "visible_case": 0},
    )
    task.validate()
    return task


def load() -> tuple[list[Task], dict[str, int]]:
    """Return (tasks, count of skipped rows by reason)."""
    from datasets import load_dataset

    tasks, skipped = [], {}
    for row in load_dataset(DATASET)["test"]:
        try:
            tasks.append(convert(row))
        except ValueError as error:
            skipped[str(error)] = skipped.get(str(error), 0) + 1
    return tasks, skipped
