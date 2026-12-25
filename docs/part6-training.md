# Part 6: training on the outcome

```bash
python -m rlsandbox.train.grpo --mix toy=352 --steps 40 --out runs/toy-s0 [--resume]
```

## Result

Qwen2.5-0.5B-Instruct, 40 steps of 8 tasks x 8 attempts on the 352 toy training tasks (no MBPP), about an hour on the
laptop. Judged once on validation: the final checkpoint and an unused seed, both fixed before the run.

| | before | after | change | 95% interval |
|---|---|---|---|---|
| toy | 34.9% | 99.6% | +64.7 | +60.3 to +69.1 |
| MBPP | 2.7% | 16.8% | +14.0 | +8.2 to +20.7 |
| headline | 18.8% | 58.2% | +39.4 | +35.7 to +43.2 |

The rule of part 5 says better (p = 0.0001). The test split is still unused.

## What was learned

The model learned to do the work, not to program better:

| validation | wrote a file, before | after | solved when written, before | after |
|---|---|---|---|---|
| toy/write | 69% | 100% | 98.9% | 100% |
| toy/fix | 15% | 99% | 9.5% | 100% |
| MBPP | 19% | 98% | 14.3% | 17.0% |

Before, most failures reran the test or chatted until the turn limit without ever writing a solution. Now the first
action is to write the answer. That habit carries over to MBPP, but an MBPP solution, once written, is about as often
right as before. (toy/fix rises because the untrained model, when it wrote at all, mostly wrote the bug back.)

Two side effects, both free under this reward, and targets for the process reward of part 7:

- It never submits (79% to 0% on toy/write). It rewrites the same file until the turn limit, so an attempt takes 6 turns.
- It never reads a file or runs a test. On MBPP, 112 of 328 attempts fail with a TypeError. A likely
  reason is that only the shown test reveals the arguments, and the model no longer looks at it.

Toy tasks are used up: from about step 10 on 95 to 100% are solved and most groups carry no signal, so they cannot
show whether the process reward helps. MBPP now has some signal:
21 of 82 validation tasks are solved at least once, against 7 before.

## Limits

One training run with one seed. The intervals cover sampling and the choice of tasks, not variation between runs.
Toy validation tasks are new instances of the 14 trained families, so 99.6% says little beyond those patterns.

## How it works

- **Reward:** `0.6 * solved + 0.2 * progress`, where progress is the share of unseen hidden cases gained over the
  starting files. Untouched buggy files pass about 14% of them, which must not pay.
- **Left out of the group:** machine failures (after two retries) and attempts whose sandbox died, because sandboxes
  were seen dying during harmless commands. The count is logged; a rise would mean the model is exploiting it.
- **Update:** GRPO with LoRA rank 16, learning rate 1e-4, advantage = reward minus group mean, no division by
  the spread, no KL penalty, unlike the original plan (`--kl-weight` turns it on; tried for two steps only). Each batch is used once, so the clipping of GRPO has no effect.
- **No-signal attempts are skipped.** If all attempts at a task score the same, the gradient is zero. A test checks
  that skipping gives the same adapter.
- **Log-prob check:** every trained token's probability is compared with the one it was sampled with; a run stops if
  they differ by more than 0.1 on average. The log shows `-` when a step had nothing to train on. Seen: 0.000 in float32, up to 0.010 in bfloat16.
- **Resume:** sampling is seeded by step, so a resumed run repeats what an uninterrupted one would do. Tested exactly on a
  tiny model, and used in the run above (stopped at step 10).

## Checks

- Overfitting 10 tasks (6 write, 4 fix; mark fixed at 80% beforehand): 43.8% before, 100% after 10 steps, 80 fresh
  attempts each. Planned for 20 steps, stopped at 10 because 90% of the groups had no signal left.
- `experiments/training_check.py`: a reloaded adapter predicts the same as the model in the trainer in float32
  (difference 0.0004). In bfloat16 they differ by rounding (about 0.05 on average for the text's own tokens): the
  trainer runs under autocast and swaps in fused kernels for some layers, evaluation does neither. With both switched on,
  the reloaded model matches exactly. Baseline and trained model were both measured the evaluation way.
- Peak GPU memory 4.0 GB. A step takes 75 to 100 s. Under steady load the laptop GPU reaches 89 C and was seen
  slowing itself to about 550 of 2100 MHz, which makes everything up to three times slower.
