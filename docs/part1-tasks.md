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
| toy (generated) | 352 | 98 | 82 | own |
| MBPP (full) | 365 | 88 | 493 | CC-BY-4.0 |

Counts are with seed 0, after deduplication (11 dropped). 7 MBPP rows are skipped because their
tests are not of the form `f(literals) == literal`.

## Limits

- Toy splits are by instance, so toy test scores only show learning on familiar patterns.
- Most MBPP tasks have three checks, one of them visible, so a pass is weak evidence.
- Comparison rules (for example float tolerance) belong to the verifier.
- Test splits are not yet deduplicated against HumanEval+, which is added with evaluation (part 5).
- MBPP reference solutions are not validated yet; that needs the sandbox and verifier (parts 2 and 3).
