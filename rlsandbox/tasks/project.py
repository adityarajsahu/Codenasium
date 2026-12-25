"""Small generated tasks spread over several files.

One fact the answer needs stands only in another file, so writing an answer without looking fails.
The code itself is a single simple line: a 0.5B model has to be able to solve the task once it has looked.

- lookup: write a function that uses a number from notes.txt
- wrong_number: solution.py uses a wrong number; the right one is in notes.txt

Tasks that need a function imported from another file were tried and dropped: shown all the files, the model
still solved 0 of 40.

Splits are by theme, so held-out tasks have names and wording never trained on.
"""

import random

from .schema import Case, Task

# (theme, parameter, a fixed amount, a rate, a limit)
THEMES = [
    ("parking", "hours", "gate fee", "hourly price", "daily maximum"),
    ("printing", "pages", "setup cost", "cost per page", "job limit"),
    ("taxi", "km", "starting fare", "fare per km", "city cap"),
    ("bakery", "loaves", "oven heating time", "baking time per loaf", "shift length"),
    ("library", "days", "desk fee", "late fee per day", "highest fine"),
    ("garden", "plants", "base amount of water", "litres per plant", "tank size"),
    ("cinema", "seats", "booking fee", "price per seat", "group maximum"),
    ("courier", "parcels", "pickup charge", "charge per parcel", "van cap"),
    ("gym", "visits", "joining fee", "cost per visit", "monthly top"),
    ("phone", "minutes", "line rental", "price per minute", "bill stop"),
    ("hotel", "nights", "cleaning fee", "price per night", "stay maximum"),
    ("laundry", "loads", "soap cost", "cost per load", "card limit"),
    ("factory", "units", "warm-up time", "time per unit", "day length"),
    ("school", "pupils", "number of spare books", "books per pupil", "shelf size"),
    ("ferry", "cars", "port due", "toll per car", "deck maximum"),
    ("studio", "songs", "room hire", "fee per song", "album cap"),
    # validation
    ("museum", "visitors", "guide fee", "ticket price", "tour cap"),
    ("farm", "cows", "feed reserve", "feed per cow", "barn size"),
    ("tailor", "shirts", "fitting fee", "sewing price per shirt", "order top"),
    ("server", "users", "idle memory", "memory per user", "memory limit"),
    # test
    ("camping", "tents", "permit cost", "price per tent", "site maximum"),
    ("dentist", "teeth", "checkup fee", "price per tooth", "insured limit"),
    ("orchard", "trees", "number of seedlings", "apples per tree", "crate size"),
    ("postage", "letters", "envelope cost", "stamp price", "bag limit"),
]
SPLIT_OF = {theme[0]: "train" if i < 16 else "validation" if i < 20 else "test" for i, theme in enumerate(THEMES)}
CASES_PER_TASK = 8


def _number(rng: random.Random) -> int:
    return rng.randint(0, 25)


def _numbers(rng: random.Random) -> list[int]:
    return [rng.randint(0, 25) for _ in range(rng.randint(0, 5))]


def _run(source: str, name: str, value: object) -> object:
    namespace: dict = {}
    exec(source, namespace)  # our own template code, not model output
    return namespace[name](value)


def _variants(theme: tuple, rng: random.Random):
    """Yield (kind, operation, parameter, prompt, starting files, solution.py that solves it, file to look at)."""
    name, x, fixed, rate, limit = theme

    # operation: (parameter, description, code, which number it uses)
    lookups = {
        "plus": (x, "{x} plus the {n}", "{x} + {k}", fixed),
        "times": (x, "{x} multiplied by the {n}", "{x} * {k}", rate),
        "capped": (x, "{x}, but never more than the {n}", "min({x}, {k})", limit),
        "above": ("xs", "how many items of the list xs are greater than the {n}", "sum(1 for v in xs if v > {k})", fixed),
    }
    repairs = {
        "less": (x, "{x} minus the {n}", "{x} - {k}", fixed),
        "each": ("xs", "a list with every item of the list xs multiplied by the {n}", "[v * {k} for v in xs]", rate),
        "atleast": (x, "{x}, but never less than the {n}", "max({x}, {k})", fixed),
        "sum": ("xs", "the sum of the list xs plus the {n}", "sum(xs) + {k}", limit),
    }
    for kind, operations in (("lookup", lookups), ("wrong_number", repairs)):
        for op, (param, text, code, wanted) in operations.items():
            number = rng.randint(*{fixed: (4, 20), rate: (3, 9), limit: (12, 24)}[wanted])
            function = f"{name}_{op}"
            head = f"def {function}({param}):\n    "
            text = text.format(x=x, n=wanted)
            if kind == "lookup":
                body = "pass"
                prompt = f"Write a function `{function}({param})` in solution.py. It should return {text}. The {wanted} is in notes.txt."
            else:
                wrong = number + rng.choice([-2, -1, 1, 2, 3])
                body = f"return {code.format(x=x, k=wrong)}"
                prompt = (f"The function `{function}({param})` in solution.py uses a wrong number. It should return {text}. "
                          f"The right {wanted} is in notes.txt. Fix it.")
            start = {"notes.txt": f"The {wanted} is {number}.\n", "solution.py": f"{head}{body}\n"}
            yield kind, op, param, prompt, start, f"{head}return {code.format(x=x, k=number)}\n", "notes.txt"


def generate(seed: int = 0) -> list[Task]:
    tasks = []
    for theme in THEMES:
        rng = random.Random(f"{seed}:{theme[0]}")
        for kind, op, param, prompt, start, solution, relevant in _variants(theme, rng):
            name = f"{theme[0]}_{op}"
            make = _numbers if param == "xs" else _number
            inputs: list = [[3, 8, 25], [], [1, 90]] if param == "xs" else [0, 1, 60]
            while len(inputs) < CASES_PER_TASK:
                if (candidate := make(rng)) not in inputs:
                    inputs.append(candidate)
            answers = [_run(solution, name, v) for v in inputs]
            # The shown example must fail on the starting files, and an empty input would show little.
            shown = next(i for i, v in enumerate(inputs) if v and _run(start["solution.py"], name, v) != answers[i])
            test = f"from solution import {name}\n\nassert {name}({inputs[shown]!r}) == {answers[shown]!r}\nprint('ok')\n"
            tasks.append(Task(
                id=f"project/{kind}/{name}", source="project", split=SPLIT_OF[theme[0]], prompt=prompt, entrypoint=name,
                files={**start, "test_solution.py": test},
                hidden_cases=[Case.of((v,), a) for v, a in zip(inputs, answers)], reference={"solution.py": solution},
                metadata={"family": theme[0], "kind": kind, "licence": "generated", "visible_case": shown,
                          "relevant": [relevant]},
            ))
    return tasks
