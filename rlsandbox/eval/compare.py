"""Is one model better than another? python -m rlsandbox.eval.compare runs/base runs/new

The score of a source (toy, mbpp, ...) is the share of attempts that solve their task. The headline
score is the plain average over sources, so a large source cannot drown out a small one.

The two models attempt the same tasks, so the comparison is per task. Under "no difference" the sign
of each task's change is arbitrary; the p-value is how often random signs give a change at least as
large. A toy "write" task and its "fix" twin count as one unit, because they share a solution.
"""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..rollout import Episode

ALPHA = 0.05
DRAWS = 10_000


@dataclass(frozen=True)
class Change:
    base: float
    new: float
    low: float  # 95% bootstrap interval of new - base, over tasks
    high: float
    p_better: float  # one-sided
    p_worse: float
    detectable: float  # smallest true improvement found 80% of the time

    @property
    def change(self) -> float:
        return self.new - self.base


@dataclass(frozen=True)
class Comparison:
    headline: Change
    sources: dict[str, Change]

    @property
    def better(self) -> bool:
        """The rule for accepting a new model: the headline improved and no source got worse."""
        return self.headline.p_better < ALPHA and not any(c.p_worse < ALPHA for c in self.sources.values())


def _by_task(episodes: list[Episode]) -> dict[tuple[str, str], list[bool]]:
    solved = defaultdict(list)
    for e in episodes:
        if e.verdict is None:
            raise ValueError(f"{e.task_id} has an unscored attempt")
        solved[(e.metadata["source"], e.task_id)].append(e.verdict.passed)
    return solved


def _change(base: float, new: float, resampled: np.ndarray, flipped: np.ndarray) -> Change:
    observed = new - base
    low, high = np.quantile(resampled, [0.025, 0.975])
    # The observed labelling counts as one of the draws, so p is never 0.
    p_better, p_worse = ((1 + np.sum(side)) / (1 + len(flipped))
                         for side in (flipped >= observed - 1e-12, flipped <= observed + 1e-12))
    return Change(base, new, float(low), float(high), float(p_better), float(p_worse),
                  float(flipped.std() * (1.645 + 0.842)))


def compare(base: list[Episode], new: list[Episode], seed: int = 0) -> Comparison:
    before, after = _by_task(base), _by_task(new)
    if {k: len(v) for k, v in before.items()} != {k: len(v) for k, v in after.items()}:
        raise ValueError("the two runs do not have the same tasks and attempts")
    if not before:
        raise ValueError("nothing to compare")
    random = np.random.default_rng(seed)
    sources, all_resampled, all_flipped = {}, [], []
    for source in sorted({source for source, _ in before}):
        units = defaultdict(list)  # change per task, grouped into units
        for key in before:
            if key[0] == source:
                units[key[1].split("/")[-1]].append(np.mean(after[key]) - np.mean(before[key]))
        total = np.array([sum(u) for u in units.values()])
        size = np.array([len(u) for u in units.values()])
        picks = random.integers(len(total), size=(DRAWS, len(total)))
        resampled = total[picks].sum(1) / size[picks].sum(1)
        flipped = random.choice([-1.0, 1.0], size=(DRAWS, len(total))) @ total / size.sum()
        rates = (float(np.mean([np.mean(v) for k, v in run.items() if k[0] == source])) for run in (before, after))
        sources[source] = _change(*rates, resampled, flipped)
        all_resampled.append(resampled)
        all_flipped.append(flipped)
    headline = _change(float(np.mean([c.base for c in sources.values()])),
                       float(np.mean([c.new for c in sources.values()])),
                       np.mean(all_resampled, axis=0), np.mean(all_flipped, axis=0))
    return Comparison(headline, sources)


def table(comparison: Comparison) -> str:
    lines = [f"{'':10s} {'base':>6s} {'new':>6s} {'change':>7s}  {'95% interval':>16s} {'p better':>9s} "
             f"{'p worse':>8s} {'detectable':>11s}"]
    for name, c in [*comparison.sources.items(), ("HEADLINE", comparison.headline)]:
        lines.append(f"{name:10s} {c.base:6.1%} {c.new:6.1%} {c.change:+7.1%}  [{c.low:+6.1%}, {c.high:+6.1%}] "
                     f"{c.p_better:9.4f} {c.p_worse:8.4f} {c.detectable:+11.1%}")
    lines.append("better: " + ("YES" if comparison.better else "no"))
    return "\n".join(lines)


def main() -> None:
    from .evaluate import load_run, mismatches

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("base", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    (base, base_info), (new, new_info) = load_run(args.base), load_run(args.new)
    if different := mismatches(base_info, new_info):
        raise SystemExit(f"these runs were measured differently and cannot be compared: {different}")
    print(table(compare(base, new)))


if __name__ == "__main__":
    main()
