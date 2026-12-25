import subprocess

import pytest

from rlsandbox.reward import CaseResult, Verdict, outcome_reward, starting_fractions
from rlsandbox.tasks import toy

try:
    reachable = subprocess.run(["docker", "version"], capture_output=True).returncode == 0
except OSError:
    reachable = False


def verdict(passes, cases=8, visible=None):
    return Verdict(tuple(CaseResult("pass" if i < passes else "wrong") for i in range(cases)), visible)


def test_solving_dominates_and_progress_is_measured_from_the_starting_files():
    assert outcome_reward(verdict(8), 0.0) == outcome_reward(verdict(8), 0.5) == pytest.approx(0.8)
    assert outcome_reward(verdict(7), 0.0) < 0.2 < 0.6
    assert outcome_reward(verdict(4), 0.5) == 0  # left as it was
    assert outcome_reward(verdict(2), 0.5) == 0  # made worse
    assert outcome_reward(verdict(6), 0.5) == pytest.approx(0.1)  # half of what was missing
    assert outcome_reward(verdict(7, visible=7), 1.0) == 0  # only the shown case is missing: no division by zero


@pytest.mark.skipif(not reachable, reason="Docker is not reachable")
def test_starting_fractions_come_from_running_the_starting_files():
    tasks = {t.id: t for t in toy.generate()}
    fix, write = tasks["toy/fix/at_most_9"], tasks["toy/write/at_most_9"]
    start = starting_fractions([fix, write])
    assert start[write.id] == 0 and 0 < start[fix.id] < 1
