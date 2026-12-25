"""Check a finished workspace against a task's hidden cases.

A fresh sandbox gets the solution and the call arguments, never the expected values.
Results come back as text and are compared here, on the host. Everything that comes
back is untrusted, but forging it does not help: a cheat would still need the answers.
"""

import ast
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass

from ..sandbox import DockerSandbox, Limits
from ..sandbox.docker import check_path
from ..tasks import Task

MAX_VALUE_CHARS = 100_000
MAX_OUTPUT_BYTES = 20_000_000  # from one sandbox, however many cases there are

# Runs inside the sandbox: forks one process per case and prints one JSON line per case. Forking
# skips Python start-up, which takes about 0.25 s under gVisor. The driver imports little, and
# before the workspace becomes importable, so files there cannot shadow what it uses.
DRIVER = r"""
import ast, json, os, signal, sys, time

def text(v):
    # Subclasses such as Counter or namedtuple are written as their plain base type.
    if v is None or isinstance(v, bool):
        return repr(v)
    if isinstance(v, float):
        r = float.__repr__(v)
        return {"inf": "1e999", "-inf": "-1e999"}.get(r, r)
    for base in (int, complex, str, bytes):
        if isinstance(v, base):
            return base.__repr__(v)
    if isinstance(v, dict):
        return "{" + ", ".join(text(k) + ": " + text(x) for k, x in v.items()) + "}"
    if isinstance(v, (set, frozenset)):
        return "{" + ", ".join(map(text, v)) + "}" if v else "set()"
    if isinstance(v, tuple):
        return "(" + "".join(text(x) + "," for x in v) + ")"
    if isinstance(v, list):
        return "[" + ", ".join(map(text, v)) + "]"
    raise TypeError("result is not a plain value")

def run_case(source, channel):
    # The solution gets /dev/null for stdin, stdout and stderr, so prints cannot disturb the result.
    null = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(null, fd)
    try:
        args = ast.literal_eval(source)
        sys.path.insert(0, os.getcwd())
        status, value = "ok", text(getattr(__import__("solution"), spec["entrypoint"])(*args))
        if len(value) > spec["max_chars"]:
            raise ValueError("result is too large")
    except BaseException as error:
        status, value = "error", type(error).__name__
    data = (status + "\n" + value).encode("utf-8", "backslashreplace")
    while data:
        data = data[os.write(channel, data):]

def wait(pid, limit):
    end = time.monotonic() + limit
    while os.waitpid(pid, os.WNOHANG)[0] == 0:
        if time.monotonic() >= end:
            return False
        time.sleep(0.002)
    return True

spec = json.load(sys.stdin)
deadline = time.monotonic() + spec["budget_s"]
for index, source in enumerate(spec["cases"]):
    started = time.monotonic()
    status, value = "no_result", ""
    left = min(spec["case_timeout_s"], deadline - started)
    try:
        if left <= 0:
            status = "timeout"
        else:
            channel = os.memfd_create("answer")
            pid = os.fork()
            if pid == 0:
                try:
                    os.setsid()
                    run_case(source, channel)
                finally:
                    os._exit(0)
            finished = wait(pid, left)
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
            if finished:
                raw = os.pread(channel, spec["max_chars"] * 4, 0).decode("utf-8", "replace")
                if "\n" in raw:
                    status, value = raw.split("\n", 1)
            else:
                status = "timeout"
                os.waitpid(pid, 0)
            os.close(channel)
    except Exception as error:
        status, value = "error", type(error).__name__
    print(json.dumps({"case": index, "status": status, "value": value,
                      "seconds": time.monotonic() - started}), flush=True)
"""


@dataclass(frozen=True)
class CaseResult:
    status: str  # pass, wrong, error, timeout or no_result
    detail: str = ""
    seconds: float = 0.0


@dataclass(frozen=True)
class Verdict:
    cases: tuple[CaseResult, ...]
    visible_case: int | None = None
    failure: str = ""  # why nothing could be run, if so

    @classmethod
    def failed(cls, task: Task, reason: str) -> "Verdict":
        """An attempt that is the model's fault but produced nothing to run."""
        return cls((CaseResult("no_result", reason),) * len(task.hidden_cases),
                   task.metadata.get("visible_case"), reason)

    @property
    def passed(self) -> bool:
        return bool(self.cases) and all(c.status == "pass" for c in self.cases)

    @property
    def fraction(self) -> float:
        """Share of cases passed, leaving out the one the model was shown."""
        unseen = [c for i, c in enumerate(self.cases) if i != self.visible_case] or self.cases
        return sum(c.status == "pass" for c in unseen) / len(unseen)


def matches(actual: object, expected: object) -> bool:
    """Python equality, except that floats may differ by a relative 1e-6 (absolute 1e-9).

    So 1 == 1.0 == True, and a list never equals a tuple. Floats inside sets and
    dict keys are compared exactly.
    """
    if isinstance(actual, (list, tuple)) and type(actual) is type(expected):
        return len(actual) == len(expected) and all(map(matches, actual, expected))
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(matches(actual[k], expected[k]) for k in expected)
    if float in (type(actual), type(expected)) and {type(actual), type(expected)} <= {int, float}:
        try:
            return math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-9)
        except OverflowError:
            return False
    return actual == expected


def _judge(value: object, expected: object) -> CaseResult:
    if not isinstance(value, str) or len(value) > MAX_VALUE_CHARS:
        return CaseResult("error", "unreadable result")
    try:
        actual = ast.literal_eval(value)
        return CaseResult("pass") if matches(actual, expected) else CaseResult("wrong", value[:200])
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return CaseResult("error", "unreadable result")


def score(task: Task, output: str) -> Verdict:
    """Turn the driver's output into a verdict. Only one answer per case is accepted."""
    answers: dict[int, list[dict]] = {}
    for line in output.splitlines():
        try:
            record = json.loads(line)
            answers.setdefault(int(record["case"]), []).append(record)
        except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
            continue
    results = []
    for index, case in enumerate(task.hidden_cases):
        found = answers.get(index, [])
        if len(found) != 1:
            results.append(CaseResult("no_result", "several answers" if found else ""))
            continue
        status, value, seconds = found[0].get("status"), found[0].get("value"), found[0].get("seconds")
        if status == "ok":
            judged = _judge(value, case.values()[1])
        else:
            status = status if status in ("error", "timeout") else "no_result"
            judged = CaseResult(status, str(value)[:200])
        seconds = float(seconds) if isinstance(seconds, (int, float)) and 0 <= seconds < 1e6 else 0.0
        results.append(CaseResult(judged.status, judged.detail, seconds))
    return Verdict(tuple(results), task.metadata.get("visible_case"))


def verify(task: Task, files: Mapping[str, str], case_timeout_s: float = 3.0, budget_s: float = 9.0,
           limits: Limits = Limits(), repeats: int = 1) -> Verdict:
    """Run the hidden cases on `files`, the exported workspace of a finished attempt.

    With `repeats`, all cases run again in new interpreters and the verdict lists every run in turn.
    Raises SandboxError if the infrastructure fails; that must not be scored.
    """
    try:
        for path, content in files.items():
            check_path(path)
            content.encode()
    except ValueError:
        return Verdict.failed(task, "unusable files")
    spec = json.dumps({
        "cases": [case.args for case in task.hidden_cases], "entrypoint": task.entrypoint,
        "case_timeout_s": case_timeout_s, "budget_s": budget_s, "max_chars": MAX_VALUE_CHARS,
    }).encode()
    for _ in range(2):  # a sandbox can die for reasons outside the solution, so try once more
        with DockerSandbox(files, image=task.image, limits=limits) as sandbox:
            results = [
                sandbox.run_argv(["python3", "-I", "-c", DRIVER], stdin=spec, timeout=budget_s + 10,
                                 output_bytes=min(MAX_OUTPUT_BYTES, 2 * len(task.hidden_cases) * (MAX_VALUE_CHARS * 6 + 1000)))
                for _ in range(repeats)
            ]
        if not results[-1].sandbox_died:
            cases = [case for result in results for case in score(task, result.output).cases]
            return Verdict(tuple(cases), task.metadata.get("visible_case"))
    return Verdict.failed(task, "sandbox died")
