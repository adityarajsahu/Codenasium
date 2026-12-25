"""The one task format every loader produces and every later stage consumes."""

import ast
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

SPLITS = ("train", "validation", "test")
# Pinned so that scores stay comparable between runs.
DEFAULT_IMAGE = "python:3.12-slim@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76"


@dataclass(frozen=True)
class Case:
    """One hidden check: call the entrypoint with `args` and compare with `expected`.

    Both are Python literals stored as text, so tuples and sets survive JSON and the
    expected answer never has to enter the sandbox.
    """

    args: str  # a tuple of positional arguments, e.g. "([1, 2], 3)"
    expected: str

    @classmethod
    def of(cls, args: tuple, expected: object) -> "Case":
        return cls(repr(tuple(args)), repr(expected))

    def values(self) -> tuple[tuple, object]:
        return ast.literal_eval(self.args), ast.literal_eval(self.expected)


@dataclass
class Task:
    id: str
    source: str
    split: str
    prompt: str
    entrypoint: str  # function in solution.py that the hidden cases call
    files: dict[str, str]  # starting workspace, visible test included
    hidden_cases: list[Case]
    reference: dict[str, str]  # files that solve the task; never shown to the model
    image: str = DEFAULT_IMAGE
    metadata: dict = field(default_factory=dict)  # "visible_case": index of the hidden case also shown

    def validate(self) -> None:
        """Raise ValueError if the task is malformed. Does not execute any code."""
        if self.split not in SPLITS:
            raise ValueError(f"{self.id}: unknown split {self.split!r}")
        if not self.hidden_cases:
            raise ValueError(f"{self.id}: no hidden cases")
        for name in [*self.files, *self.reference]:
            path = PurePosixPath(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"{self.id}: unsafe file path {name!r}")
        for case in self.hidden_cases:
            args, _ = case.values()
            if not isinstance(args, tuple):
                raise ValueError(f"{self.id}: case args must be a tuple")
        tree = ast.parse(self.reference.get("solution.py", ""))
        if self.entrypoint not in {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}:
            raise ValueError(f"{self.id}: reference does not define {self.entrypoint!r}")

    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        return cls(**{**data, "hidden_cases": [Case(**c) for c in data["hidden_cases"]]})


def save_jsonl(tasks: list[Task], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(t)) + "\n" for t in tasks))


def load_jsonl(path: Path) -> list[Task]:
    with path.open() as handle:
        tasks = [Task.from_dict(json.loads(line)) for line in handle if line.strip()]
    for task in tasks:
        task.validate()
    return tasks
