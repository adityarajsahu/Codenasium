# Part 4: agent loop

`run_episodes(tasks, backend, chat, config) -> list[Episode]` (`rlsandbox/rollout/`).
Try it with `python -m rlsandbox.rollout.run --split train --limit 64`; traces go to `runs/`.

## How it works

- Each round generates one turn for every active attempt in one batch, runs the tool calls in parallel,
  and refills free slots. Sandboxes start during the first generation; verification runs alongside later rounds.
- The conversation is one append-only token list with a mask. Past turns are never rendered again.
- Attempts end as `submitted`, `turn_limit`, `token_budget`, `no_tool_calls` (3 turns in a row without a
  well-formed call), `end_of_text`, `sandbox_died` or `infra`. The workspace is scored in every case except
  `infra`, which means the machine failed and has no verdict. A workspace lost with its sandbox scores zero.
- Control strings such as `<|im_end|>` in files or tool output are broken up, so they stay plain text.
- Templates without tool support get the tools described in the first user message.

## Sampling

`HFBackend` has its own loop. `model.generate` would apply Qwen's default repetition penalty, top-k and top-p,
which TRL cannot reproduce. Tokens are drawn from softmax(logits / temperature), as TRL assumes.

When a quarter or less of a batch is still generating after 32 steps, those turns pause and continue next round.

`experiments/agent_trl_step.py` runs one GRPO step with this loop as `rollout_func`. In float32, 1679 model
tokens matched the trainer's log-probabilities to within 0.00005, and training peaked at 2.29 GB. The batch TRL
trains on equals our tokens and mask exactly. An attempt with reward `None` gets an advantage of 0.

## First look at Qwen2.5-0.5B (train split, before any training)

The model first treated the task's function as a tool (`add_3(x=5)`) and solved 0 of 32. A worked example in
the prompt fixed that. On the same 48 tasks, one attempt each:

| prompt | solved |
|---|---|
| worked example `double(x)` | 13 (27%) |
| worked example `double(x)` and starting files | 4 (8%) |
| worked example `shout(s)`, now in use | 8 (17%) |

`double(x)` was replaced because it is the answer to the toy task `multiply_2`. With it, toy/write scored 12 of 16;
with `shout(s)`, 7 of 16. So part of the earlier score probably came from the example resembling the tasks.

The next sample still used `double(x)`, so its toy/write figure is too high. 24 other tasks, 8 attempts each, 6 turns at most, temperature 1:

| group | tasks | solved attempts | tasks with both passes and failures |
|---|---|---|---|
| toy/write | 3 | 83% | 3 |
| toy/fix | 7 | 4% | 2 |
| MBPP | 14 | 2% | 1 |

In 137 of 192 attempts the model never wrote a file. 29 of 70 submissions came right after a failing test run.
The sample is small, so treat these as rough. They are not baselines; part 5 measures those.

## Speed

192 attempts took 345 s, 305 s of it generation, with the laptop in power-saver mode. A decoding step takes
about 45 to 50 ms for 1 row or 64, so the CPU is the limit. Re-reading the whole context each round was about a
third of generation time; keeping the cache between turns would remove most of that.

In performance mode the same 64 attempts took 37 s to generate instead of 76 s (about 21 ms per step). Re-reading
the context is now about half of that.

## Carry forward

- Train on toy tasks first (part 6): most MBPP groups have no signal at this model size.
- An untouched buggy file already earns partial credit (up to 0.43 above). T should count only improvement over
  the starting files.
- The prompt was chosen on training tasks only. Keep it that way.
