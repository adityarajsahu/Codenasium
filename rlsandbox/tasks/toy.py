"""Very easy generated tasks, so a sub-0.5B model passes some attempts and fails others.

Each family has a "write the function" variant and a "fix the one-line bug" variant.
Splits are by instance, so toy test scores measure familiar patterns only; MBPP is
the harder held-out measure.
"""

import random

from .schema import Case, Task


def _int(rng: random.Random) -> int:
    return rng.randint(-30, 60)


def _ints(rng: random.Random) -> list[int]:
    return [rng.randint(-10, 40) for _ in range(rng.randint(0, 7))]


def _word(rng: random.Random) -> str:
    return "".join(rng.choice("abcde") for _ in range(rng.randint(0, 6)))


# name: (parameter, argument maker, description, correct expression, buggy expression)
FAMILIES = {
    "add": ("x", _int, "return x plus {k}", "x + {k}", "x - {k}"),
    "subtract": ("x", _int, "return x minus {k}", "x - {k}", "{k} - x"),
    "multiply": ("x", _int, "return x multiplied by {k}", "x * {k}", "x + {k}"),
    "divisible_by": ("x", _int, "return True if x is divisible by {k}, else False", "x % {k} == 0", "x % {k} != 0"),
    "remainder": ("x", _int, "return the remainder of x divided by {k}", "x % {k}", "x // {k}"),
    "greater_than": ("x", _int, "return True if x is greater than {k}, else False", "x > {k}", "x < {k}"),
    "at_least": ("x", _int, "return the larger of x and {k}", "max(x, {k})", "min(x, {k})"),
    "at_most": ("x", _int, "return the smaller of x and {k}", "min(x, {k})", "max(x, {k})"),
    "count_above": ("xs", _ints, "return how many items of the list xs are greater than {k}",
                    "sum(1 for v in xs if v > {k})", "sum(v for v in xs if v > {k})"),
    "keep_below": ("xs", _ints, "return a list of the items of xs that are less than {k}, in order",
                   "[v for v in xs if v < {k}]", "[v for v in xs if v > {k}]"),
    "scale_all": ("xs", _ints, "return a list with every item of xs multiplied by {k}",
                  "[v * {k} for v in xs]", "[v + {k} for v in xs]"),
    "sum_plus": ("xs", _ints, "return the sum of the list xs plus {k}", "sum(xs) + {k}", "len(xs) + {k}"),
    "first_items": ("xs", _ints, "return the first {k} items of the list xs", "xs[:{k}]", "xs[{k}:]"),
    "repeat_text": ("s", _word, "return the string s repeated {k} times", "s * {k}", "s + str({k})"),
}
PARAMETERS = range(2, 21)
CASES_PER_TASK = 8


def _solution(name: str, param: str, expression: str) -> str:
    return f"def {name}({param}):\n    return {expression}\n"


def generate(seed: int = 0) -> list[Task]:
    """All toy tasks, deterministically split about 70/15/15."""
    tasks = []
    for family, (param, make, description, good, bad) in FAMILIES.items():
        for k in PARAMETERS:
            name = f"{family}_{k}"
            rng = random.Random(f"{seed}:{name}")
            reference = _solution(name, param, good.format(k=k))
            namespace: dict = {}
            exec(reference, namespace)  # our own template code, not model output
            # Include values around k, and a list longer than k, so comparisons and slices have an effect.
            edges = {int: [k, k + 1, 0], list: [[k - 1, k, k + 1], [], list(range(1, k + 3))], str: ["ab", ""]}
            inputs = edges[type(make(rng))]
            while len(inputs) < CASES_PER_TASK:
                candidate = make(rng)
                if candidate not in inputs:
                    inputs.append(candidate)
            cases = [Case.of((v,), namespace[name](v)) for v in inputs]
            # One split per (family, k), so the write and fix variants never straddle splits.
            roll = random.Random(f"{seed}:split:{name}").random()
            split = "train" if roll < 0.70 else "validation" if roll < 0.85 else "test"

            # The shown example must fail on the buggy version, or it would say there is nothing to fix.
            buggy: dict = {}
            exec(_solution(name, param, bad.format(k=k)), buggy)
            visible_case = max(i for i, v in enumerate(inputs) if buggy[name](v) != namespace[name](v))
            shown = inputs[visible_case]
            visible = f"from solution import {name}\n\nassert {name}({shown!r}) == {namespace[name](shown)!r}\nprint('ok')\n"
            task_text = description.format(k=k)
            variants = {
                "write": (
                    f"Write a function `{name}({param})` in solution.py. It should {task_text}.",
                    f"def {name}({param}):\n    pass\n",
                ),
                "fix": (
                    f"The function `{name}({param})` in solution.py has a bug. It should {task_text}. Fix it.",
                    _solution(name, param, bad.format(k=k)),
                ),
            }
            for kind, (prompt, start) in variants.items():
                tasks.append(Task(
                    id=f"toy/{kind}/{name}", source="toy", split=split, prompt=prompt, entrypoint=name,
                    files={"solution.py": start, "test_solution.py": visible},
                    hidden_cases=cases, reference={"solution.py": reference},
                    metadata={"family": family, "kind": kind, "licence": "generated",
                              "visible_case": visible_case},
                ))
    return tasks
