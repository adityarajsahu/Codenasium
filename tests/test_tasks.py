import dataclasses
import re

import pytest

from rlsandbox.reward.validate import trivial_answer
from rlsandbox.tasks import Case, Task, load_jsonl, project, save_jsonl, toy
from rlsandbox.tasks.humaneval import parse_cases
from rlsandbox.tasks.mbpp import convert, parse_assert
from rlsandbox.tasks.splits import deduplicate, fingerprints


def passes(task: Task, source: str) -> bool:
    """Run trusted toy code in-process. Model code must never be run like this."""
    namespace: dict = {}
    exec(source, namespace)
    function = namespace[task.entrypoint]
    return all(function(*args) == expected for args, expected in (c.values() for c in task.hidden_cases))


def test_toy_references_pass_and_starting_files_fail():
    for task in toy.generate():
        task.validate()
        assert passes(task, task.reference["solution.py"]), task.id
        assert not passes(task, task.files["solution.py"]), task.id
        assert trivial_answer(task) is None, task.id
        shown = dataclasses.replace(task, hidden_cases=[task.hidden_cases[task.metadata["visible_case"]]])
        assert not passes(shown, task.files["solution.py"]), task.id


def test_toy_generation_is_deterministic_and_splits_do_not_leak():
    tasks = toy.generate()
    assert tasks == toy.generate()
    assert {t.split for t in tasks} == {"train", "validation", "test"}
    split_of: dict = {}
    for task in deduplicate(tasks):  # a few toy pairs, such as x * 7 and s * 7, have the same code
        for print_ in fingerprints(task):
            assert split_of.setdefault(print_, task.split) == task.split
    kept = {t.id for t in deduplicate(tasks)}
    assert len(kept) > 0.9 * len(tasks)
    assert all(("toy/fix/" + i.split("/")[2] in kept) == ("toy/write/" + i.split("/")[2] in kept) for i in kept)


def test_tasks_solvable_without_solving_them_are_flagged():
    def reason(*cases, shown=0):
        task = toy.generate()[0]
        task.hidden_cases, task.metadata = [Case.of(a, e) for a, e in cases], {"visible_case": shown}
        return trivial_answer(task)

    # Special-casing the shown input and returning a constant would pass both of these.
    assert reason(((1,), True), ((2,), False), ((3,), False)) == "constant answer"
    assert reason(((1,), 9), ((2,), 2), ((3,), 3)) == "returns an argument unchanged"
    assert reason(((1,), 2)) == "no unseen cases"
    assert reason(((1,), True), ((2,), False), ((3,), True)) is None


def test_jsonl_round_trip_keeps_tuples_and_sets(tmp_path):
    task = toy.generate()[0]
    task.hidden_cases = [Case.of(((1, 2),), {3})]
    save_jsonl([task], tmp_path / "t.jsonl")
    assert load_jsonl(tmp_path / "t.jsonl")[0].hidden_cases[0].values() == (((1, 2),), {3})


def test_parse_assert():
    name, case = parse_assert("assert f([1, 2], -3) == (4,)")
    assert name == "f" and case.values() == (([1, 2], -3), (4,))
    for bad in ["assert int(f(1)) == 2", "assert f(Pair(1, 2)) == 3", "assert f(x=1) == 2", "assert f(1) > 0"]:
        with pytest.raises(ValueError):
            parse_assert(bad)


def test_mbpp_convert_and_cross_split_dedup():
    row = {
        "task_id": 1,
        "text": "Add one.",
        "code": "def inc(x):\r\n\treturn x + 1",
        "test_list": ["assert inc(1) == 2", "assert inc(2) == 3"],
        "test_setup_code": "",
        "challenge_test_list": [],
    }
    train, test = convert(row, "train"), convert({**row, "task_id": 2}, "test")
    assert len(train.hidden_cases) == 2
    assert [t.id for t in deduplicate([train, test])] == ["mbpp/2"]


def test_renamed_copies_are_duplicates():
    row = {"task_id": 1, "text": "Add.", "code": "def inc(x):\n    y = x + 1\n    return y",
           "test_list": ["assert inc(1) == 2", "assert inc(2) == 3"], "test_setup_code": "", "challenge_test_list": []}
    renamed = {**row, "task_id": 2, "text": "Something else.", "code": "import math\ndef up(n):\n    r = n + 1\n    return r",
               "test_list": ["assert up(1) == 2", "assert up(2) == 3"]}
    different = {**renamed, "task_id": 3, "text": "Third.", "code": "def up(n):\n    r = n + 2\n    return r"}
    tasks = [convert(row, "train"), convert(renamed, "test"), convert(different, "train")]
    assert [t.id for t in deduplicate(tasks)] == ["mbpp/2", "mbpp/3"]


def test_humaneval_tests_are_read_without_running_them():
    source = ("import nothing_installed\ndef assertion(out, exp, atol):\n    pass\ndef check(candidate):\n"
              "    inputs = [[1, 'a'], [2, 'b']]\n    results = [(1,), None]\n"
              "    for i, (inp, exp) in enumerate(zip(inputs, results)):\n        assertion(candidate(*inp), exp, {})\n")
    assert [c.values() for c in parse_cases(source.format(0))] == [((1, "a"), (1,)), ((2, "b"), None)]
    for bad in (source.format("1e-06"), source.replace("[(1,), None]", "[f(1), None]"), "def check(c):\n    pass\n", ""):
        with pytest.raises(ValueError):
            parse_cases(bad)


def test_unsafe_paths_are_rejected():
    task = toy.generate()[0]
    task.files = {"../escape.py": ""}
    with pytest.raises(ValueError):
        task.validate()


def test_project_tasks_need_a_look_at_the_other_files():
    tasks = project.generate()
    assert tasks == project.generate() and len({t.id for t in tasks}) == len(tasks)
    themes = {}
    for task in tasks:
        task.validate()
        assert trivial_answer(task) is None, task.id
        assert themes.setdefault(task.metadata["family"], task.split) == task.split
        if task.metadata["kind"] == "wrong_number":
            args, expected = task.hidden_cases[task.metadata["visible_case"]].values()
            assert project._run(task.files["solution.py"], task.entrypoint, *args) != expected, task.id
        # What has to be looked up is neither in the prompt nor in the starting solution.
        fact = task.files[task.metadata["relevant"][0]]
        number = re.search(r"\d+", fact).group()
        assert number not in re.findall(r"\d+", task.prompt + task.files["solution.py"]), task.id
    assert deduplicate(tasks) == tasks
