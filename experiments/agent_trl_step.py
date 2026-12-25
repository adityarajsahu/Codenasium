"""One GRPO step on real agent episodes: python experiments/agent_trl_step.py --dtype float32

Checks that TRL accepts the agent loop as its `rollout_func`, that the log-probabilities recorded
while sampling match the trainer's own, that TRL trains on exactly our tokens and mask, that a missing reward
does no harm, and that the step changes the adapter.
"""

import argparse
import tempfile

import torch
from datasets import Dataset
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

from rlsandbox.rollout import AgentConfig, as_trl, run_episodes
from rlsandbox.rollout.backend import HFBackend
from rlsandbox.rollout.run import load_model, summarise
from rlsandbox.tasks import toy

parser = argparse.ArgumentParser()
parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
parser.add_argument("--max-turns", type=int, default=4)
args = parser.parse_args()

ATTEMPTS = 8
model, chat, eos, pad = load_model("Qwen/Qwen2.5-0.5B-Instruct", args.dtype)
tasks = {t.id: t for t in toy.generate() if t.split == "train" and t.id in ("toy/write/add_4", "toy/write/at_most_9",
                                                                          "toy/write/multiply_3", "toy/fix/add_4")}
tasks = dict(list(tasks.items())[:2])
config = AgentConfig(concurrency=16, max_turns=args.max_turns, max_turn_tokens=200, max_episode_tokens=2048)
backend = HFBackend(model, eos, pad)
seen = []


def rollout(prompts, trainer):
    backend.model = trainer.accelerator.unwrap_model(trainer.model)
    episodes = run_episodes([tasks[p] for p in prompts], backend, chat, config)
    seen.extend(episodes)
    return as_trl(episodes)


def reward(episode, **kwargs):
    # None marks a machine failure, which TRL leaves out of the group.
    rewards = [None if e.verdict is None else 0.6 * e.verdict.passed + 0.2 * e.verdict.fraction for e in episode]
    rewards[3] = None  # as if the machine had failed here
    return rewards


differences = []


class CheckingTrainer(GRPOTrainer):
    def _generate_and_score_completions(self, inputs):
        batch = super()._generate_and_score_completions(inputs)
        for i, episode in enumerate(seen):
            real = batch["completion_mask"][i].bool()
            assert batch["completion_ids"][i][real].tolist() == episode.completion_ids
            assert batch["tool_mask"][i][real].tolist() == episode.env_mask
        print("batch equals the episodes; longest has", max(sum(e.env_mask) for e in seen), "model tokens")
        print("advantages:", [round(a, 2) for a in batch["advantages"].tolist()])
        policy = self.accelerator.unwrap_model(self.model)
        policy.eval()
        for episode in seen:
            ids = torch.tensor([episode.context], device=policy.device)
            with torch.no_grad(), self.accelerator.autocast():
                logps, _, _ = self._get_per_token_logps_and_entropies(
                    policy, ids, torch.ones_like(ids), len(episode.completion_ids))
            mask = torch.tensor(episode.env_mask).bool()
            differences.append((logps[0].float().cpu() - torch.tensor(episode.logprobs))[mask].abs())
        policy.train()
        torch.cuda.reset_peak_memory_stats()
        return batch


with tempfile.TemporaryDirectory() as output:
    trainer = CheckingTrainer(
        model=model, processing_class=chat.tokenizer, reward_funcs=reward, rollout_func=rollout,
        train_dataset=Dataset.from_dict({"prompt": list(tasks)}),  # the task id stands in for the prompt
        peft_config=LoraConfig(r=16, lora_alpha=32, target_modules="all-linear", task_type="CAUSAL_LM"),
        args=GRPOConfig(output_dir=output, max_steps=1, num_generations=ATTEMPTS, per_device_train_batch_size=1,
                        gradient_accumulation_steps=len(tasks) * ATTEMPTS, gradient_checkpointing=True,
                        bf16=args.dtype == "bfloat16", loss_type="grpo", scale_rewards="none", temperature=1.0,
                        learning_rate=1e-4, report_to="none", save_strategy="no", logging_steps=1,
                        disable_tqdm=True),
    )
    trainer.train()

print(summarise(seen))
gap = torch.cat(differences)
print(f"dtype={args.dtype} model tokens={gap.numel()} log-prob gap: mean={gap.mean():.5f} max={gap.max():.5f}")
moved = sum(p.abs().sum().item() for n, p in trainer.model.named_parameters() if "lora_B" in n)
print(f"adapter changed: {moved > 0}; training peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
print("rewards:", [round(r, 2) if r is not None else None for r in reward(seen)])
