# Part 0 findings

Machine: RTX 3060 Laptop (6 GB), Ubuntu 24.04. Model: `Qwen/Qwen2.5-0.5B-Instruct` (0.49B).
Versions: torch 2.16.0, transformers 5.27.1, trl 1.20.0, peft 0.22.0, Docker 29.10.2, runsc 20261224.

## Decision: use TRL's GRPOTrainer with our own `rollout_func`

No custom training loop and no vLLM for local development.

- `rollout_func` works with in-process generation (`use_vllm=False`).
- The trainer uses our token IDs as given; `env_mask` excludes tool output from the loss.
- Prompts arrive already repeated `num_generations` times; return one episode per entry.
- `scale_rewards="none"` subtracts the group mean without dividing by the standard deviation.
- `rollout_func` is marked experimental in TRL, so the version is pinned.

## Token and log-probability match

Two turns with a tool result between them, generation log-probs against the trainer's:

| dtype | mean diff | max diff |
|---|---|---|
| float32 | 0.0000 | 0.0000 |
| bfloat16 | about 0.02 | about 0.24 |

The tokens match; the bfloat16 gap is rounding.

## Memory and speed

16 episodes, micro-batch 1, gradient checkpointing, LoRA r=16, bfloat16 (`experiments/trl_rollout_spike.py`):

| episode tokens | generation peak | training peak |
|---|---|---|
| 1024 | 2.07 GB | 1.21 GB |
| 2048 | 2.33 GB | 1.35 GB |
| 4096 | 3.66 GB | 1.62 GB |

Generation speed by batch size (512-token prompt, 64 new tokens):

| batch | tokens/s | peak |
|---|---|---|
| 8 | 151 | 1.19 GB |
| 16 | 295 | 1.39 GB |
| 32 | 481 | 1.79 GB |
| 64 | 712 | 2.59 GB |

So the agent loop (part 4) should generate for all active episodes in one batch, not one task at a time.
Longer prompts will use more memory than this table shows.
