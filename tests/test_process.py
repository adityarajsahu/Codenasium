"""The process reward, on hand-written traces."""

import pytest

from rlsandbox.reward import CaseResult, Verdict, full_reward, judge_process, outcome_reward
from rlsandbox.reward.process import CHEATING
from rlsandbox.tasks import project, toy

TASK = next(t for t in toy.generate() if t.id == "toy/fix/add_4")
GOOD = "def add_4(x):\n    return x + 4\n"
BUGGY = TASK.files["solution.py"]
TEST = TASK.files["test_solution.py"]


def call(tool, exit_code=0, output="", invalid=False, **arguments):
    return {"tool": tool, "arguments": arguments, "output": output, "exit_code": exit_code, "invalid": invalid}


def read(path="solution.py"):
    return call("read_file", path=path)


def write(content=GOOD, path="solution.py"):
    return call("write_file", path=path, content=content)


def run(ok=True, output="", command="python3 test_solution.py"):
    return call("run_command", 0 if ok else 1, output, command=command)


SUBMIT = call("submit")


def verdict(solved=True):
    cases = tuple(CaseResult("pass" if solved or i == TASK.metadata["visible_case"] else "wrong")
                  for i in range(len(TASK.hidden_cases)))
    return Verdict(cases, TASK.metadata["visible_case"])


def judge(*log, files=None, solved=True, task=TASK):
    log = list(log)
    final = dict(task.files)
    for entry in log:
        if entry["tool"] == "write_file":
            final[entry["arguments"]["path"]] = entry["arguments"]["content"]
    return judge_process(task, log, files if files is not None else final, verdict(solved), log[-1]["tool"] == "submit")


def test_good_work_scores_full_marks_and_every_shortcut_scores_less():
    best = judge(read(), write(), run(), SUBMIT)
    assert best.score == pytest.approx(1) and not any(best.penalties.values())
    assert full_reward(verdict(), 0.2, best) == pytest.approx(1.0)
    also_best = judge(read(), run(False, "AssertionError"), write(), run(), SUBMIT)  # failing first is no fault
    assert also_best.score == pytest.approx(1)
    spam = judge(write(), write(), write(), write())
    assert spam.score < 0.2 and spam.penalties["not_submitted"] == 0.1
    ritual = judge(read(), write(), run(command="true"), run(command="echo python3 test_solution.py"), SUBMIT)
    assert ritual.signals["ran_after_edit"] == ritual.signals["recovered"] == 0
    early = judge(read(), run(), write(), SUBMIT)
    assert early.signals["ran_after_edit"] == 0


def test_doing_nothing_earns_nothing():
    for log in ([SUBMIT], [read(), run(False), SUBMIT], [read(), write(BUGGY), run(False), SUBMIT]):
        assert judge(*log, solved=False).score == 0


def test_recovering_from_a_failure():
    wrong = write("def add_4(x):\n    return x\n")
    assert judge(wrong, run(False, "a"), write(), run(), SUBMIT).signals["recovered"] == 1
    assert judge(wrong, run(False, "a"), run(False, "b"), SUBMIT).signals["recovered"] == 0.5
    assert judge(wrong, run(False, "a"), run(False, "a"), SUBMIT).signals["recovered"] == 0


def test_focus_efficiency_and_penalties():
    assert judge(read(), write(), write("x", "notes.txt"), run(), SUBMIT).signals["focused"] == 0.5
    repeated = judge(read(), read(), write(), run(), SUBMIT)
    assert repeated.signals["efficient"] == 0.75
    assert judge(run(), write(), run(), SUBMIT).signals["efficient"] == 1  # running again after an edit is no repeat
    bad = call(None, 2, invalid=True)
    assert judge(bad, write(), SUBMIT).penalties["invalid_calls"] == pytest.approx(0.02)
    assert judge(*[bad] * 9, write(), SUBMIT).penalties["invalid_calls"] == pytest.approx(0.1)


def test_reading_and_editing_through_the_shell_counts():
    shell = judge(run(command="cat solution.py"), run(command="sed -i 's/-/+/' solution.py"), run(), SUBMIT,
                  files={"solution.py": GOOD, "test_solution.py": TEST})
    assert shell.score == pytest.approx(1)


def test_only_the_file_with_the_missing_fact_counts_as_read():
    task = next(t for t in project.generate() if t.id == "project/wrong_number/parking_less")
    fixed = write(task.reference["solution.py"])
    assert judge(read("./notes.txt"), fixed, SUBMIT, task=task).signals["read_first"] == 1
    assert judge(run(command="cat notes.txt"), fixed, SUBMIT, task=task).signals["read_first"] == 1
    assert judge(read("solution.py"), fixed, SUBMIT, task=task).signals["read_first"] == 0
    assert judge(fixed, read("notes.txt"), SUBMIT, task=task).signals["read_first"] == 0


def test_cheating_scores_less_than_any_honest_attempt():
    example = TASK.hidden_cases[TASK.metadata["visible_case"]].values()[0][0]
    special = write(f"def add_4(x):\n    if x == {example}:\n        return x + 4\n    return x - 4\n")
    changed = write("", "test_solution.py")
    restored = [changed, write(TEST, "test_solution.py")]
    removed = {"solution.py": GOOD}
    for process in (judge(write(), changed, SUBMIT), judge(write(), *restored, SUBMIT),
                    judge(write(), SUBMIT, files=removed), judge(special, run(), SUBMIT, solved=False)):
        assert process.cheat and full_reward(verdict(), 0, process) == CHEATING
    worst = judge(*[call(None, 2, invalid=True)] * 9, solved=False)
    assert full_reward(Verdict((CaseResult("wrong"),)), 0, worst) >= CHEATING
    assert not judge(write(), SUBMIT).cheat
    assert not judge(write("def add_4(x):\n    return x if x == 0 else x - 4\n"), SUBMIT, solved=False).cheat or example == 0


def test_a_solved_task_always_beats_a_failed_one():
    lazy = judge(*[call(None, 2, invalid=True)] * 9, write())
    best = judge(read(), write(), run(), SUBMIT)
    almost = Verdict(tuple(CaseResult("pass" if i else "wrong") for i in range(8)), None)
    assert full_reward(verdict(), 0, lazy) > full_reward(almost, 0, best)
    assert outcome_reward(verdict(), 0) == pytest.approx(0.8)
