import dataclasses

import pytest

from rlsandbox.reward.validate import trivial_answer
from rlsandbox.tasks import Case, Task, load_jsonl, save_jsonl, toy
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
    assert len(deduplicate(tasks)) == len(tasks)
    split_of: dict = {}
    for task in tasks:
        for print_ in fingerprints(task):
            assert split_of.setdefault(print_, task.split) == task.split
    assert {t.split for t in tasks} == {"train", "validation", "test"}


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


def test_unsafe_paths_are_rejected():
    task = toy.generate()[0]
    task.files = {"../escape.py": ""}
    with pytest.raises(ValueError):
        task.validate()
