"""Part 0 experiment: can TRL's GRPOTrainer train on our own multi-turn rollouts?

Answers three questions on the local GPU:
  1. Does `rollout_func` work without vLLM (in-process generation)?
  2. Do the trainer's log-probabilities match those recorded at generation time?
  3. How much GPU memory do generation and training need at a given episode length?

Usage: python experiments/trl_rollout_spike.py --seq-len 2048
"""

import argparse
import tempfile
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
NEW_TOKENS = 64  # per turn
NUM_GENERATIONS = 8
TASKS = 2

parser = argparse.ArgumentParser()
parser.add_argument("--seq-len", type=int, default=2048, help="approximate tokens per episode")
parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=getattr(torch, args.dtype), device_map="cuda")
stats = {"sampled": {}, "diffs": []}


def generate(model, rows):
    """Sample NEW_TOKENS for each row (all the same length); return tokens and log-probs."""
    input_ids = torch.tensor(rows, device=model.device)
    out = model.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        do_sample=True,
        temperature=1.0,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        min_new_tokens=NEW_TOKENS,
        max_new_tokens=NEW_TOKENS,
        pad_token_id=tokenizer.pad_token_id,
        return_dict_in_generate=True,
        output_logits=True,
    )
    tokens = out.sequences[:, input_ids.size(1) :]
    logps = torch.stack([step.float().log_softmax(-1) for step in out.logits], dim=1)
    logps = logps.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    return tokens.tolist(), logps.tolist()


def rollout(prompts, trainer):
    """Two model turns with a fake tool result in between, kept as one append-only token list."""
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = trainer.accelerator.unwrap_model(trainer.model)
    was_training = model.training
    model.eval()

    prompt_ids, completion_ids, env_mask, logprobs = [], [], [], []
    # TRL passes each prompt already repeated `num_generations` times, and expects one episode per entry.
    for start in range(0, len(prompts), NUM_GENERATIONS):
        group = prompts[start : start + NUM_GENERATIONS]
        messages = group[0]
        assert all(other == messages for other in group), "repeats of a prompt are not consecutive"
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_dict=False)
        first, first_logps = generate(model, [prompt] * NUM_GENERATIONS)

        head = "<|im_end|>\n<|im_start|>user\n<tool_response>\n"
        tail = "\n</tool_response><|im_end|>\n<|im_start|>assistant\n"
        head_ids = tokenizer.encode(head, add_special_tokens=False)
        tail_ids = tokenizer.encode(tail, add_special_tokens=False)
        pad_len = max(8, args.seq_len - len(prompt) - 2 * NEW_TOKENS - len(head_ids) - len(tail_ids))
        filler = tokenizer.encode("test_output line ok\n" * args.seq_len, add_special_tokens=False)
        tool = head_ids + filler[:pad_len] + tail_ids

        second, second_logps = generate(model, [prompt + t + tool for t in first])

        for a, a_logps, b, b_logps in zip(first, first_logps, second, second_logps):
            prompt_ids.append(prompt)
            completion_ids.append(a + tool + b)
            env_mask.append([1] * len(a) + [0] * len(tool) + [1] * len(b))
            logprobs.append(a_logps + [0.0] * len(tool) + b_logps)
            stats["sampled"][tuple(a + tool + b)] = logprobs[-1]

    model.train(was_training)
    stats["gen_s"] = time.perf_counter() - started
    stats["gen_gb"] = torch.cuda.max_memory_allocated() / 1e9
    return {"prompt_ids": prompt_ids, "completion_ids": completion_ids, "env_mask": env_mask, "logprobs": logprobs}


class CheckingTrainer(GRPOTrainer):
    """Compares the trainer's log-probs with the ones recorded at generation time."""

    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        # TRL only stores old log-probs when a batch is reused, so recompute them with its own method.
        model = self.accelerator.unwrap_model(self.model)
        was_training = model.training
        model.eval()
        rows = zip(
            batch["prompt_ids"], batch["prompt_mask"], batch["completion_ids"], batch["completion_mask"],
            batch["tool_mask"],
        )
        for prompt_ids, prompt_mask, ids, mask, keep in rows:
            n = int(mask.sum())
            prompt_ids = prompt_ids[prompt_mask.bool()]
            input_ids = torch.cat([prompt_ids, ids[:n]]).unsqueeze(0)
            with torch.no_grad(), self.accelerator.autocast():
                logps, _, _ = self._get_per_token_logps_and_entropies(
                    model, input_ids, torch.ones_like(input_ids), n
                )
            recorded = torch.tensor(stats["sampled"][tuple(ids[:n].tolist())], device=ids.device)
            model_tokens = keep[:n].bool()
            stats["diffs"].append((logps[0].float() - recorded)[model_tokens].abs().cpu())
        model.train(was_training)
        torch.cuda.reset_peak_memory_stats()
        return batch


def reward(completion_ids, **kwargs):
    """Arbitrary but varied, so advantages are non-zero."""
    return [float(sum(ids[:NEW_TOKENS]) % 7) / 6 for ids in completion_ids]


prompts = [[{"role": "user", "content": f"Write a Python function that adds {i} to x."}] for i in range(TASKS)]
micro_steps = TASKS * NUM_GENERATIONS

with tempfile.TemporaryDirectory() as output_dir:
    config = GRPOConfig(
        output_dir=output_dir,
        max_steps=1,
        num_generations=NUM_GENERATIONS,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=micro_steps,
        gradient_checkpointing=True,
        bf16=args.dtype == "bfloat16",
        beta=0.05,
        loss_type="grpo",
        scale_rewards="none",
        learning_rate=1e-4,
        logging_steps=1,
        report_to="none",
        save_strategy="no",
        max_completion_length=args.seq_len,
    )
    trainer = CheckingTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=reward,
        args=config,
        train_dataset=Dataset.from_dict({"prompt": prompts}),
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
        rollout_func=rollout,
    )
    started = time.perf_counter()
    trainer.train()
    total_s = time.perf_counter() - started
    train_gb = torch.cuda.max_memory_allocated() / 1e9

diffs = torch.cat(stats["diffs"])
print(f"\nseq_len={args.seq_len} episodes={len(stats['diffs'])} model_tokens={diffs.numel()}")
print(f"log-prob difference: mean={diffs.mean():.4f} p99={diffs.quantile(0.99):.4f} max={diffs.max():.4f}")
print(f"peak GPU memory: generation={stats['gen_gb']:.2f} GB, training={train_gb:.2f} GB")
print(f"dtype={args.dtype} time: generation={stats['gen_s']:.1f} s, whole step={total_s:.1f} s")
