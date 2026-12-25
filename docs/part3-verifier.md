# Part 3: verifier

`verify(task, files) -> Verdict` (`rlsandbox/reward/verifier.py`) scores a finished workspace.
It needs only the exported files, so saved attempts can be scored again later.

## How it works

1. A new sandbox gets the files and the call arguments. The expected values never enter it.
2. A driver forks one process per case, so a loop, exit or changed global affects only that case.
3. Results come back as Python literals and are compared on the host.
4. Anything other than exactly one readable answer for a case is a failure.

`passed` is S. `fraction` is T, and leaves out the case the model was shown.

## Comparison rule

Python equality, with floats allowed a relative difference of 1e-6 (absolute 1e-9). So `1 == 1.0 == True`,
and a list never equals a tuple. `Counter`, `namedtuple` and similar count as their base type.
Results that are not plain values fail.

## Limits and failures

- 3 s per case and 9 s for all cases. The slowest accepted reference case took 0.42 s with 24 at once.
- If the sandbox dies, the attempt is retried once in a new one and then fails.
  That case has `Verdict.failure == "sandbox died"`; training (part 6) should drop it, not score it.
- `SandboxError` means Docker failed. It propagates and must not be scored.

## What this does not stop

A solution can still hardcode answers it remembers from pretraining, and MBPP is public. Most MBPP tasks
have only two unseen cases, so a wrong solution can pass by luck, especially when the answer is True or False.

## Task validation

`python -m rlsandbox.reward.validate` writes the usable tasks to `data/tasks/validated/`, which later
stages load. It runs each reference three times and drops 91 of 1554 tasks, none of them toy tasks:

| reason | MBPP | HumanEval+ |
|---|---|---|
| a constant passes every unseen case | 69 | 9 |
| returning an argument unchanged passes every unseen case | 12 | 0 |
| reference fails (`mbpp/123` is too slow) | 1 | 0 |

| split | toy | MBPP | HumanEval+ | total |
|---|---|---|---|---|
| train | 352 | 307 | – | 659 |
| validation | 68 | 82 | – | 150 |
| test | 70 | 444 | 140 | 654 |

Only unseen cases count for the first two, because a cheat can special-case the one it was shown.
Scores on these subsets are not comparable with published MBPP or HumanEval+ scores.

A full run takes about 7 minutes; results are cached per task, and the cache resets when the verifier changes.

## Capacity

`experiments/verifier_capacity.py`, one run, GPU idle, one attempt in eight looping forever:
16 attempts took 12 s and 64 took 22 s. Most of that is container start-up.
