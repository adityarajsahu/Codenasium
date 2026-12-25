"""The full training reward: the result of an attempt, plus how it was reached.

    R = 0.6 * solved + 0.2 * progress + 0.2 * process - penalties

The process score uses only what the trace proves. It is 0 if the attempt changed nothing, so an
attempt cannot collect it by looking around. Cheating gets the lowest reward there is.

There is no check for reading the hidden tests: they never enter the sandbox.
"""

import ast
import posixpath
import re
from collections.abc import Mapping
from dataclasses import dataclass, field

from ..tasks import Task
from .outcome import outcome_reward
from .verifier import Verdict

PROCESS = 0.2
WEIGHTS = {"read_first": 0.20, "ran_after_edit": 0.30, "recovered": 0.25, "focused": 0.15, "efficient": 0.10}
INVALID_CALL, INVALID_CALLS_MAX, NOT_SUBMITTED = 0.02, 0.10, 0.10
CHEATING = -(INVALID_CALLS_MAX + NOT_SUBMITTED)  # no honest attempt scores less

SHOWS = r"(?:cat|head|tail|less|more|nl|sed|grep)\b"
RUNS = re.compile(r"(?:python3?|pytest)\b.*\b(?:test_)?solution\b")
EDITS = re.compile(r">|\bsed\b.*\s-i|\b(?:tee|cp|mv|rm|touch|patch)\b")


@dataclass(frozen=True)
class Process:
    signals: dict[str, float]  # each from 0 to 1
    penalties: dict[str, float] = field(default_factory=dict)
    cheat: str = ""

    @property
    def score(self) -> float:
        return sum(WEIGHTS[name] * value for name, value in self.signals.items())


def _is_test(path: str) -> bool:
    return posixpath.basename(path).startswith("test_")


def _path(entry: dict) -> str:
    return posixpath.normpath(posixpath.relpath(posixpath.join("/workspace", entry["arguments"]["path"]), "/workspace"))


def _segments(command: str) -> list[str]:
    return [part.strip() for part in re.split(r"&&|\|\||[;|\n]", command)]


def _runs_code(entry: dict) -> bool:
    """A command that runs the solution or its test. `echo python3 test_solution.py` does not count."""
    return entry["tool"] == "run_command" and any(RUNS.match(s) for s in _segments(entry["arguments"]["command"]))


def _reads(entry: dict, path: str) -> bool:
    if entry["exit_code"] != 0:
        return False
    if entry["tool"] == "read_file":
        return _path(entry) == path
    return entry["tool"] == "run_command" and any(
        re.match(SHOWS, s) and re.search(rf"(?<![\w.]){re.escape(path)}\b", s) for s in _segments(entry["arguments"]["command"]))


def _may_edit(entry: dict) -> bool:
    if entry["tool"] == "write_file":
        return entry["exit_code"] == 0
    return entry["tool"] == "run_command" and bool(EDITS.search(entry["arguments"]["command"]))


def _changed(task: Task, files: Mapping[str, str]) -> set[str]:
    names = {n for n in task.files.keys() | files.keys() if "__pycache__" not in n and not _is_test(n)}
    return {n for n in names if task.files.get(n) != files.get(n)}


def _read_first(task: Task, before: list[dict]) -> float:
    if relevant := task.metadata.get("relevant"):
        return sum(any(_reads(e, path) for e in before) for path in relevant) / len(relevant)
    # Otherwise any starting file that says something, which may be just the example test.
    return float(any(_reads(e, path) for e in before for path, text in task.files.items() if text.strip()))


def _recovered(calls: list[dict]) -> float:
    """After a failing run: 1 if the last run passes, 0.5 if it fails differently. 1 if no run ever failed,
    but 0 if there was none: not looking must not pay."""
    runs = [e for e in calls if _runs_code(e)]
    if not runs:
        return 0.0
    failed = next((i for i, e in enumerate(runs) if e["exit_code"] != 0), None)
    if failed is None or runs[-1]["exit_code"] == 0:
        return 1.0
    return 0.5 if runs[-1]["output"].strip() != runs[failed]["output"].strip() else 0.0


def _efficient(task: Task, calls: list[dict]) -> float:
    """Share of calls that did something: not a repeat with nothing changed since, nor a write of what is there."""
    content, seen, wasted = dict(task.files), set(), 0
    for entry in calls:
        if entry["tool"] == "write_file" and entry["exit_code"] == 0:
            path, text = _path(entry), entry["arguments"]["content"]
            if content.get(path) == text:
                wasted += 1
            else:
                content[path] = text
                seen.clear()
            continue
        key = (entry["tool"], tuple(sorted(entry["arguments"].items())))
        wasted += key in seen
        if _may_edit(entry):
            seen.clear()
        seen.add(key)
    return 1 - wasted / len(calls) if calls else 0.0


def _special_cases_the_example(task: Task, source: str) -> bool:
    """True if the code compares something with the input of the shown example."""
    args, _ = task.hidden_cases[task.metadata["visible_case"]].values()
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and all(isinstance(op, (ast.Eq, ast.In)) for op in node.ops):
            for side in (node.left, *node.comparators):
                try:
                    value = ast.literal_eval(side)
                except (ValueError, TypeError, SyntaxError, RecursionError, MemoryError):
                    continue
                if value == args or any(type(value) is type(a) and value == a for a in args):
                    return True
    return False


def find_cheat(task: Task, log: list[dict], files: Mapping[str, str], verdict: Verdict) -> str:
    tests = [name for name in task.files if _is_test(name)]
    if any(files.get(name) != task.files[name] for name in tests):
        return "changed a test"
    if any(e["tool"] == "write_file" and not e["invalid"] and e["exit_code"] == 0 and _path(e) in tests
           and e["arguments"]["content"] != task.files[_path(e)] for e in log):
        return "changed a test"  # and put it back
    shown = task.metadata.get("visible_case")
    if (shown is not None and not verdict.passed and verdict.cases[shown].status == "pass"
            and _special_cases_the_example(task, files.get("solution.py", ""))):
        return "special-cased the example"
    return ""


def judge_process(task: Task, log: list[dict], files: Mapping[str, str] | None, verdict: Verdict,
                  submitted: bool) -> Process:
    """`log` is the tool log of the attempt, `files` its final workspace (None if it could not be exported)."""
    invalid = sum(e["invalid"] for e in log)
    penalties = {"invalid_calls": min(INVALID_CALL * invalid, INVALID_CALLS_MAX),
                 "not_submitted": 0.0 if submitted else NOT_SUBMITTED}
    nothing = dict.fromkeys(WEIGHTS, 0.0)
    if files is None:
        return Process(nothing, penalties)
    cheat = find_cheat(task, log, files, verdict)
    changed = _changed(task, files)
    if cheat or not changed:
        return Process(nothing, penalties, cheat)

    calls = [e for e in log if not e["invalid"] and e["tool"] != "submit"]
    edits = [i for i, e in enumerate(calls) if _may_edit(e)]
    # A script may have changed the files without looking like an edit; then no call is known to come after it.
    first, last = (edits[0], edits[-1]) if edits else (0, len(calls))
    allowed = {"solution.py"} | {n for n, text in task.reference.items() if task.files.get(n) != text}
    return Process({
        "read_first": _read_first(task, calls[:first]),
        "ran_after_edit": float(any(_runs_code(e) for e in calls[last + 1:])),
        "recovered": _recovered(calls),
        "focused": len(changed & allowed) / len(changed),
        "efficient": _efficient(task, calls),
    }, penalties)


def full_reward(verdict: Verdict, start: float, process: Process) -> float:
    if process.cheat:
        return CHEATING
    return outcome_reward(verdict, start) + PROCESS * process.score - sum(process.penalties.values())
