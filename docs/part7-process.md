# Part 7: the process reward

## The rule, fixed before any training run of this part

Question: does scoring how an attempt was made give a better model than scoring only its result?

- **Arms:** `--reward outcome` (0.6 solved + 0.2 progress) and `--reward full` (the same, plus 0.2 process, minus penalties).
- **Same for both:** code, base model, 25 steps of 8 tasks x 8 attempts, the same tasks
  (`--mix toy=64,project=128,mbpp=128`), learning rate 1e-4, 8 turns, training seeds 0, 1 and 2.
- **Judged by:** pass rate on validation, never the reward. Final checkpoint only, 4 attempts per task, evaluation seed 10.
- **The process reward helps if**, with the attempts of the three seeds put together, `compare` says better
  (headline p < 0.05, no source significantly worse), **and** the headline is higher in each of the three pairs of runs.
  The second condition is there because the test covers tasks and sampling, not the luck of a training run.
- Reward weights are not tuned on validation. "No" is a result, not a reason to try again until it says yes.
- The test split stays unused.

Changed once, after a 10-step pilot of the full reward (seed 100, not part of the comparison) and before any run
of the comparison: 25 steps instead of 40, because a step takes about 130 s and the pilot had learned most by step 10.
All six runs are made and reported, whatever the first ones show.
