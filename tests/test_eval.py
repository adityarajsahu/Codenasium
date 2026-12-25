import dataclasses

import numpy as np
import pytest

from rlsandbox.eval import evaluate as evaluate_module
from rlsandbox.eval.compare import compare, table
from rlsandbox.eval.evaluate import evaluate, load_run, mismatches, save_run
from rlsandbox.reward import CaseResult, Verdict
from rlsandbox.rollout import AgentConfig, Episode
from rlsandbox.tasks import toy

ATTEMPTS = 4


def run(rates, seed, tasks=None):
    """Made-up results: {source: (number of tasks, chance of solving one)}."""
    random = np.random.default_rng(seed)
    episodes = []
    for source, (count, rate) in rates.items():
        for i in range(count):
            name = f"toy/{'write' if i % 2 else 'fix'}/f_{i // 2}" if source == "toy" else f"{source}/{i}"
            # Tasks differ in difficulty, the same way in every run.
            chance = np.clip(rate + 0.3 * np.sin(i) * (0 < rate < 1), 0, 1)
            for _ in range(ATTEMPTS):
                status = "pass" if random.random() < chance else "wrong"
                episodes.append(Episode(name, [1], verdict=Verdict((CaseResult(status),)), metadata={"source": source}))
    return episodes


BASE = {"toy": (68, 0.3), "mbpp": (87, 0.0)}


def test_equal_models_are_rarely_called_better():
    results = [compare(run(BASE, 2 * i), run(BASE, 2 * i + 1), seed=i) for i in range(200)]
    assert np.mean([r.better for r in results]) < 0.09  # nominally 0.05
    covered = np.mean([r.headline.low <= 0 <= r.headline.high for r in results])
    assert covered > 0.90


def test_a_real_improvement_is_found_and_the_stated_sensitivity_is_right():
    assert compare(run(BASE, 0), run({**BASE, "toy": (68, 0.5)}, 1)).better
    detectable = compare(run(BASE, 0), run(BASE, 1)).sources["toy"].detectable
    better_toy = {**BASE, "toy": (68, 0.3 + detectable)}
    power = np.mean([compare(run(BASE, 2 * i), run(better_toy, 2 * i + 1)).sources["toy"].p_better < 0.05
                     for i in range(100)])
    assert 0.6 < power < 0.97  # aims for 0.8


def test_a_gain_does_not_excuse_a_loss_elsewhere():
    base = {"toy": (68, 0.3), "mbpp": (87, 0.5)}
    result = compare(run(base, 0), run({"toy": (68, 0.9), "mbpp": (87, 0.3)}, 1))
    assert result.headline.p_better < 0.05 and result.sources["mbpp"].p_worse < 0.05 and not result.better


def test_nothing_solved_and_identical_runs():
    zero = {"mbpp": (20, 0.0)}
    result = compare(run(zero, 0), run(zero, 1))
    assert not result.better and result.headline.p_better == 1.0 and "no" in table(result)
    assert not compare(run(BASE, 0), run(BASE, 0)).better


def test_headline_weighs_sources_equally():
    result = compare(run(BASE, 0), run({"toy": (68, 1.0), "mbpp": (87, 0.0)}, 1))
    assert result.headline.new == pytest.approx(0.5)


def test_mismatched_or_unscored_runs_are_refused():
    base = run(BASE, 0)
    for other in (base[:-1], base[ATTEMPTS:], []):
        with pytest.raises(ValueError):
            compare(base, other)
    with pytest.raises(ValueError, match="unscored"):
        compare(base, [dataclasses.replace(base[0], verdict=None), *base[1:]])
    assert mismatches({"seed": 1, "agent": 1, "adapter": None}, {"seed": 2, "agent": 1, "adapter": "x"}) == {}
    assert mismatches({"prompts": "a"}, {"prompts": "b"}) == {"prompts": ("a", "b")}


def test_machine_failures_are_repeated_and_never_dropped(monkeypatch, tmp_path):
    tasks = toy.generate()[:3]
    calls = []

    def fake_run(todo, backend, chat, config, timings):
        calls.append([t.id for t in todo])
        broken = len(calls) <= failures
        return [Episode(t.id, [1], end_reason="infra" if broken and i == 0 else "submitted",
                        files={"solution.py": ""}, metadata={"source": "toy"},
                        verdict=None if broken and i == 0 else Verdict((CaseResult("wrong"),),
                                                                        failure="sandbox died" if i == 1 else ""))
                for i, t in enumerate(todo)]

    monkeypatch.setattr(evaluate_module, "run_episodes", fake_run)
    monkeypatch.setattr(evaluate_module, "verify", lambda task, files: Verdict((CaseResult("pass"),)))
    failures = 2
    episodes = evaluate(tasks, None, None, attempts=2, config=AgentConfig())
    assert [len(c) for c in calls] == [6, 1, 1]
    assert [e.task_id for e in episodes] == [t.id for t in tasks for _ in range(2)]
    assert [e.verdict.passed for e in episodes] == [False, True, False, False, False, False]
    save_run(tmp_path, episodes, {"seed": 0})
    assert load_run(tmp_path) == (episodes, {"seed": 0})

    calls.clear()
    failures = 99
    with pytest.raises(RuntimeError, match="machine"):
        evaluate(tasks, None, None, attempts=1, config=AgentConfig())
