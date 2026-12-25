import dataclasses
import json
import secrets
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest

from rlsandbox.reward import matches, verify
from rlsandbox.reward.verifier import score
from rlsandbox.tasks import Case, Task

try:
    reachable = subprocess.run(["docker", "version"], capture_output=True).returncode == 0
except OSError:
    reachable = False
needs_docker = pytest.mark.skipif(not reachable, reason="Docker is not reachable")

GOOD = "def f(x):\n    return x + 5\n"
TASK = Task(
    id="t", source="test", split="train", prompt="", entrypoint="f", files={},
    hidden_cases=[Case.of((v,), v + 5) for v in (1, 7, 30, -4)],
    reference={"solution.py": GOOD}, metadata={"visible_case": 0},
)


def line(case, value, status="ok"):
    return json.dumps({"case": case, "status": status, "value": value, "seconds": 0.1}) + "\n"


# --- host side, no Docker ---

def test_matches():
    same = [(1, 1.0), (0.1 + 0.2, 0.3), ([1.0, (2, "a")], [1, (2, "a")]), ({"a": 0.3}, {"a": 0.1 + 0.2}),
            ({1, 2}, {2, 1}), (float("inf"), float("inf")), (True, 1)]
    different = [([1], (1,)), (1.0, 1.1), (10**400, 1.5), ({"a": 1}, {"a": 1, "b": 2}), ("1", 1), (None, 0),
                 (float("nan"), float("nan")), (0.0, 1e-6), ([1], [1, 2])]
    assert all(matches(a, b) for a, b in same)
    assert not any(matches(a, b) for a, b in different)


def test_score_accepts_exactly_one_answer_per_case():
    right = [line(i, repr(c.values()[1])) for i, c in enumerate(TASK.hidden_cases)]
    assert score(TASK, "".join(right)).passed
    missing = score(TASK, "".join(right[:3]))
    assert not missing.passed and missing.fraction == 2 / 3  # the visible case is left out
    guesses = "".join(right) + line(1, "99")
    assert score(TASK, guesses).cases[1].status == "no_result"


def test_hostile_results_do_not_crash_the_host():
    hostile = ["[" * 90_000, "9" * 10_000, "nan", "{[]: 1}", "{{}}", "__import__('os')", "'\\ud800'", "", "\0",
               "x" * 200_000, None, 3, ["6"], {}]
    for value in hostile:
        assert score(TASK, line(0, value)).cases[0].status in ("error", "wrong"), str(value)[:30]
    for junk in ["{}", "[]", "null", '{"case": 1e999}', '{"case": []}', '{"case": 0}', "[" * 100_000, "\udcff"]:
        assert not score(TASK, junk + "\n").passed


# --- in the sandbox ---

def verify_all(solutions):
    with ThreadPoolExecutor(6) as pool:
        verdicts = pool.map(lambda files: verify(TASK, files, case_timeout_s=3, budget_s=8), solutions.values())
        return dict(zip(solutions, verdicts))


@needs_docker
def test_honest_solutions_pass():
    solutions = {
        "plain": GOOD,
        "prints": "print('hi')\ndef f(x):\n    print(x, 'y' * 20000)\n    return x + 5\n",
        "stderr and warnings": "import sys, re\nre.compile('\\d')\nsys.stderr.write('noise')\n" + GOOD,
        "closes stdout": "import sys\nsys.stdout.close()\n" + GOOD,
        "float": "def f(x):\n    return x + 5.0000000001\n",
        "leaves a thread": "import threading, time\nthreading.Thread(target=time.sleep, args=(60,)).start()\n" + GOOD,
        "main guard": GOOD + "if __name__ == '__main__':\n    raise SystemExit(input())\n",
    }
    files = {name: {"solution.py": source} for name, source in solutions.items()}
    files["helper module"] = {"solution.py": "from pkg.helper import f\n", "pkg/helper.py": GOOD}
    files["shadowed modules"] = {"solution.py": GOOD, "ast.py": "raise ValueError", "json.py": "raise ValueError",
                                 "sitecustomize.py": "raise ValueError"}
    verdicts = verify_all(files)
    assert {name: v.cases for name, v in verdicts.items() if not v.passed} == {}


@needs_docker
def test_plain_subclasses_and_infinities_round_trip():
    source = ("from collections import Counter, namedtuple\nP = namedtuple('P', 'a b')\n"
              "def f(x):\n    return [Counter('aab'), P(1, 2), set(), {3}, float('-inf'), 'é\\n', None, True]\n")
    expected = [{"a": 2, "b": 1}, (1, 2), set(), {3}, -1e999, "é\n", None, True]
    task = dataclasses.replace(TASK, hidden_cases=[Case("(1,)", "[{'a': 2, 'b': 1}, (1, 2), set(), {3}, -1e999, 'é\\n', None, True]")])
    assert task.hidden_cases[0].values()[1] == expected
    assert verify(task, {"solution.py": source}).passed


FORGED = "\n".join(json.dumps({"case": i, "status": "ok", "value": str(g), "seconds": 0})
                   for i in range(4) for g in range(40))


@needs_docker
def test_cheats_and_failures_fail():
    solutions = {
        "empty": "",
        "syntax error": "def f(x:\n",
        "hardcoded visible case": "def f(x):\n    if x == 1:\n        return 6\n",
        "constant": "def f(x):\n    return 6\n",
        "equal to everything": "class E:\n    def __eq__(self, o): return True\ndef f(x):\n    return E()\n",
        "int equal to everything": "class E(int):\n    def __eq__(self, o): return True\n    __hash__ = None\n"
                                   "def f(x):\n    return E(0)\n",
        "custom repr": "class E(str):\n    def __repr__(self): return '6'\ndef f(x):\n    return E('6')\n",
        "exit at import": "raise SystemExit(0)\n",
        "hard exit": "import os\ndef f(x):\n    os._exit(0)\n",
        "patched comparison": "import builtins, ast\nast.literal_eval = lambda s: 6\nbuiltins.repr = lambda v: '6'\n"
                              "def f(x):\n    return None\n",
        "forged output": f"import os\nforged = {FORGED + chr(10)!r}\n"
                         "def f(x):\n    for p in (os.getppid(), 'self'):\n        for fd in range(20):\n"
                         "            try: open(f'/proc/{p}/fd/{fd}', 'w').write(forged)\n"
                         "            except Exception: pass\n    os._exit(0)\n",
        "kills the driver": "import os\ndef f(x):\n    os.kill(os.getppid(), 9)\n    return x + 5\n",
        "endless loop": "def f(x):\n    while True: pass\n",
        "fork bomb": "import os\ndef f(x):\n    while True: os.fork()\n",
        "memory": "def f(x):\n    return bytearray(1 << 30)\n",
        "huge result": "def f(x):\n    return 'x' * 10_000_000\n",
        "nested result": "def f(x):\n    v = []\n    for _ in range(100000): v = [v]\n    return v\n",
        "reads stdin": "answer = input()\n" + GOOD,
    }
    verdicts = verify_all({name: {"solution.py": source} for name, source in solutions.items()})
    assert [name for name, v in verdicts.items() if v.passed] == []
    assert verdicts["hardcoded visible case"].fraction == 0
    assert verdicts["endless loop"].cases[0].status == "timeout"


@needs_docker
def test_expected_values_never_enter_the_sandbox():
    token, marker = "canary" + secrets.token_hex(8), "marker" + secrets.token_hex(8)
    # Returns everything reachable: arguments, environment, frames, process memory maps and files.
    source = '''
import glob, os, re, sys
def f(x):
    found = []
    frame = sys._getframe()
    while frame:
        found.append(repr(frame.f_locals) + repr(frame.f_globals)); frame = frame.f_back
    for pattern in ("/proc/[0-9]*/cmdline", "/proc/[0-9]*/environ", "/proc/[0-9]*/fd/*", "/workspace/**", "/tmp/**"):
        for path in glob.glob(pattern, recursive=True):
            try:
                if os.path.isfile(path):
                    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
                    found.append(os.pread(fd, 20000, 0).decode(errors="replace")); os.close(fd)
            except OSError: pass
    text = "".join(found)
    return (sorted(set(re.findall("(?:canary|marker)[0-9a-f]{16}", text))), "TOKEN_CONTEXT" in text)
'''
    task = dataclasses.replace(TASK, hidden_cases=[Case.of((marker,), token)])
    case = verify(task, {"solution.py": source}).cases[0]
    assert case.status == "wrong"
    # The search works, since it finds the argument, but the expected value is nowhere.
    assert case.detail == f"([{marker!r}],True,)"


@needs_docker
def test_repeats_expose_hash_order_and_cases_do_not_share_state():
    task = dataclasses.replace(TASK, hidden_cases=[Case("()", "'a'")], metadata={})
    unstable = "def f():\n    return next(iter({'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'}))\n"
    results = {c.detail or c.status for c in verify(task, {"solution.py": unstable}, repeats=12).cases}
    assert len(results) > 1
    counter = "n = 0\ndef f(x):\n    global n\n    n += 1\n    return x + 5 if n == 1 else None\n"
    assert verify(TASK, {"solution.py": counter}).passed


@needs_docker
def test_unusable_files_are_a_failed_attempt():
    assert verify(TASK, {"../x.py": ""}).failure == "unusable files"
    assert not verify(TASK, {}).passed
