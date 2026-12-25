# Part 5: evaluation

```bash
python -m rlsandbox.eval.evaluate --split validation --seed 0 --out runs/my-run [--adapter folder]
python -m rlsandbox.eval.compare runs/baseline-val-0 runs/my-run
```

## The rule, fixed before any training

The score of a source (toy, MBPP, HumanEval+) is the share of attempts that solve their task. The headline score is
the plain average over sources. A new model is better if

1. the headline improves with p < 0.05 (one-sided), and
2. no source gets worse with p < 0.05.

The p-value comes from a paired sign-flip test over tasks, the 95% interval from a bootstrap over tasks. A toy "write"
task and its "fix" twin count as one unit. In simulations, equal models were called better in 12 of 200 trials (6%).

The second condition mainly protects the toy score. MBPP starts so low that a significant drop is almost impossible.

Validation chooses between checkpoints. The test split is for one final comparison, with both models measured then;
no model has been run on it yet.

## Fixed settings

Temperature 0.7, 6 turns, 384 tokens per turn, 4096 per attempt, 4 attempts per task. Chosen on training tasks
(60 tasks, 2 attempts each):

| temperature | turns | solved | time |
|---|---|---|---|
| 1.0 | 6 | 12.5% | 113 s |
| 1.0 | 12 | 16.7% | 181 s |
| 0.7 | 6 | 20.0% | 99 s |
| 0.7 | 12 | 22.5% | 157 s |

Each run records the model revision and hashes of the tasks, prompts, verifier and agent code (`rollout/` and `sandbox/`). Runs that differ in any of these
or in the settings are refused. After a change
to that code, the baseline has to be measured again. Machine failures are repeated, so every run has every attempt.

## Baseline: Qwen2.5-0.5B-Instruct on validation

`runs/baseline-val-0` is the baseline to compare against; seed 1 only measures the noise.

150 tasks, 600 attempts per run, about 8 to 9 minutes each:

| | seed 0 | seed 1 | change | 95% interval | detectable |
|---|---|---|---|---|---|
| toy | 34.9% | 34.6% | -0.4 | -5.9 to +5.1 | 6.9 points |
| MBPP | 2.7% | 2.1% | -0.6 | -3.0 to +1.8 | 3.0 points |
| headline | 18.8% | 18.3% | -0.5 | -3.4 to +2.5 | 3.7 points |

"Detectable" is the smallest true improvement the test would find 80% of the time. The toy score hides a split:
about 68% on "write" tasks and 1.5% on "fix" tasks.

Reruns with the same seed are not bit-identical, because attempts share one random stream and one batch.
The intervals cover sampling noise and the choice of tasks. They do not cover variation between training runs.
