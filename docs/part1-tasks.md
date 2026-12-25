# Part 1: tasks

Build with `python -m rlsandbox.tasks.build` (writes `data/tasks/{train,validation,test}.jsonl`).

## Format

A `Task` has a prompt, a starting workspace (`files`, including one visible test), an entrypoint,
hidden cases, reference files, an image and metadata. User tasks use the same JSON lines format.

Hidden tests are data, not code: each case is `(arguments, expected)` stored as Python literals.
The verifier (part 3) can then send only the arguments into the sandbox and compare results outside it.
Tasks that need arbitrary test code (multi-file, SWE-style) will need a second test kind later.

## Sources

| source | train | validation | test | licence |
|---|---|---|---|---|
| toy (generated) | 352 | 68 | 70 | own |
| MBPP (full) | 342 | 87 | 486 | CC-BY-4.0 |
| HumanEval+ | – | – | 149 | Apache-2.0 |

Counts are with seed 0, after deduplication and before validation (see part 3). 7 MBPP rows are skipped because their
tests are not of the form `f(literals) == literal`.

## Limits

- Toy splits are by instance, so toy test scores only show learning on familiar patterns.
- Most MBPP tasks have three checks, one of them visible, so a pass is weak evidence.
- Duplicates are found by identical prompts or by identical solutions after renaming. Two MBPP training tasks that
  pose the same problem as a HumanEval+ task were removed by hand. Other paraphrases may remain.
- HumanEval+ keeps 30 random cases per task and skips 9 tasks whose tests are not plain comparisons.
