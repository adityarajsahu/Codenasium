"""Train a LoRA adapter: python -m rlsandbox.train.grpo --mix toy=64 --steps 40 --out runs/my-training

Each step attempts `tasks-per-step` tasks `attempts` times in sandboxes, scores the attempts and
updates the adapter once. An attempt is reinforced by how much better it did than the average attempt
at the same task. `--reward outcome` scores only the result, `--reward full` also how it was reached
(rlsandbox/reward/process.py). `--mix toy=64,mbpp=128` picks that many tasks from each source.
Add --resume to continue a stopped run from its last checkpoint.

The output folder holds settings.json, metrics.jsonl (one line per step), episodes/ (every attempt)
and checkpoint-N folders, which `rlsandbox.eval.evaluate --adapter` accepts.
"""

import argparse
import json
import random
import subprocess
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import PrinterCallback, TrainerCallback
from transformers.trainer_utils import get_last_checkpoint
from trl import GRPOConfig, GRPOTrainer

from ..eval.evaluate import AGENT, TEMPERATURE
from ..reward import full_reward, judge_process, outcome_reward, starting_fractions, verify
from ..reward.process import WEIGHTS
from ..rollout import AgentConfig, Episode, as_trl, run_episodes, save_episodes
from ..rollout.backend import HFBackend
from ..rollout.run import load_model
from ..sandbox import sweep
from ..tasks import Task, load_jsonl

# The trainer recomputes the probability of every sampled token. In bfloat16 the two differ by about
# 0.02 on average from rounding; much more means it is training on something other than what was sampled.
MAX_LOGPROB_GAP = 0.1
MACHINE_RETRIES = 2
NO_SIGNAL = 1e-6  # an advantage below this is rounding: every attempt at the task scored the same


@dataclass(frozen=True)
class TrainConfig:
    model: str = "Qwen/Qwen2.5-0.5B-Instruct"
    reward: str = "full"  # or "outcome"
    steps: int = 100
    tasks_per_step: int = 8
    attempts: int = 8
    learning_rate: float = 1e-4
    kl_weight: float = 0.0  # penalty for moving away from the original model
    lora_rank: int = 16
    micro_batch: int = 1
    save_every: int = 10
    seed: int = 0
    dtype: str = "bfloat16"


class Rollouts:
    """TRL's `rollout_func`: plays the tasks it is given and returns the tokens with their rewards."""

    def __init__(self, tasks: list[Task], start: dict[str, float], backend: HFBackend, chat, out: Path,
                 seed: int, reward: str, agent: AgentConfig = AGENT):
        if reward not in ("full", "outcome"):
            raise ValueError(f"unknown reward {reward!r}")
        self.tasks, self.start, self.backend, self.chat = {t.id: t for t in tasks}, start, backend, chat
        self.out, self.seed, self.kind, self.agent = out, seed, reward, agent

    def __call__(self, prompts: list[str], trainer: GRPOTrainer) -> dict[str, list]:
        began = time.monotonic()
        step = trainer.state.global_step
        torch.cuda.empty_cache()  # training leaves the memory in differently sized pieces
        self.backend.model = trainer.accelerator.unwrap_model(trainer.model)
        # Seeding by step means a resumed run draws what the uninterrupted one would have.
        self.backend.random.manual_seed(self.seed * 1_000_003 + step)
        episodes = self.play([self.tasks[p] for p in prompts])
        rewards = [self.reward(e) for e in episodes]
        save_episodes(episodes, self.out / "episodes" / f"step-{step:05d}.jsonl")
        torch.cuda.empty_cache()

        metrics = trainer._metrics["train"]
        metrics["rollout_seconds"].append(time.monotonic() - began)
        for name, value in describe(episodes).items():
            metrics[name].append(value)
        return {**{k: v for k, v in as_trl(episodes).items() if k != "episode"}, "outcome": rewards}

    def play(self, tasks: list[Task]) -> list[Episode]:
        episodes = run_episodes(tasks, self.backend, self.chat, self.agent)
        for _ in range(MACHINE_RETRIES):
            failed = [i for i, e in enumerate(episodes) if e.end_reason == "infra"]
            if not failed:
                break
            for i, episode in zip(failed, run_episodes([tasks[i] for i in failed], self.backend, self.chat, self.agent)):
                episodes[i] = episode
        for task, episode in zip(tasks, episodes):
            if episode.verdict and episode.verdict.failure == "sandbox died" and episode.files is not None:
                episode.verdict = verify(task, episode.files)
        return episodes

    def reward(self, episode: Episode) -> float | None:
        """None leaves the attempt out of its group. Sandboxes were seen dying during harmless commands.

        The process is judged and recorded whichever reward is used, so that the two can be compared.
        """
        if episode.verdict is None or episode.end_reason == "sandbox_died":
            return None
        task, start = self.tasks[episode.task_id], self.start[episode.task_id]
        process = judge_process(task, episode.tool_log, episode.files, episode.verdict, episode.end_reason == "submitted")
        reward = (full_reward(episode.verdict, start, process) if self.kind == "full"
                  else outcome_reward(episode.verdict, start))
        episode.metadata |= {"process": process.score, **process.signals, "cheat": process.cheat, "reward": reward}
        return reward


def describe(episodes: list[Episode]) -> dict[str, float]:
    scored = [e for e in episodes if e.verdict is not None]
    groups: dict[str, list[Episode]] = {}
    for e in scored:
        kind = e.metadata.get("kind")
        groups.setdefault(e.metadata["source"] + (f"/{kind}" if kind else ""), []).append(e)
    count = max(len(scored), 1)
    ends = Counter(e.end_reason for e in episodes)
    judged = [e.metadata for e in episodes if "process" in e.metadata]
    return {
        "solved": sum(e.verdict.passed for e in scored) / count,
        **{f"solved/{name}": sum(e.verdict.passed for e in group) / len(group) for name, group in groups.items()},
        **{name: sum(m[name] for m in judged) / max(len(judged), 1) for name in ("process", *WEIGHTS)},
        "cheats": sum(bool(m["cheat"]) for m in judged),
        "submitted": ends["submitted"] / len(episodes),
        "turns": sum(len(e.turns) for e in episodes) / len(episodes),
        "sandbox_died": ends["sandbox_died"], "infra": ends["infra"],
    }


def outcome(completions, outcome, **_) -> list[float | None]:
    return outcome


class Trainer(GRPOTrainer):
    """Skips attempts that cannot teach anything, and checks for the others that the trained
    probabilities are those the tokens were sampled with."""

    def _get_per_token_logps_and_entropies(self, *args, **kwargs):
        result = super()._get_per_token_logps_and_entropies(*args, **kwargs)
        self._last_logps = result[0].detach()
        return result

    def _compute_loss(self, model, inputs):
        if self.beta == 0 and inputs["advantages"].abs().max() < NO_SIGNAL:
            return 0.0 * next(p for p in model.parameters() if p.requires_grad).sum()  # what it would be, for free
        loss = super()._compute_loss(model, inputs)
        mask = (inputs["completion_mask"] * inputs["tool_mask"]).bool()
        gap = (self._last_logps - inputs["sampling_per_token_logps"])[mask].abs().mean().item()
        self._metrics["train"]["logprob_gap"].append(gap)
        return loss


class Progress(TrainerCallback):
    def __init__(self, out: Path):
        self.path, self.began = out / "metrics.jsonl", time.monotonic()

    def on_log(self, args, state, control, logs=None, **_):
        if "reward" not in logs:  # the summary at the end
            return
        now = time.monotonic()
        record = {"step": state.global_step, "seconds": now - self.began, **logs}
        self.began = now
        with self.path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        solved = " ".join(f"{k.removeprefix('solved/')} {v:.0%}" for k, v in logs.items() if k.startswith("solved/"))
        gap = f"{logs['logprob_gap']:.3f}" if "logprob_gap" in logs else "-"  # nothing had to be trained on
        print(f"step {state.global_step:4d}  reward {logs['reward']:.3f}  solved {logs['solved']:.0%} ({solved})  "
              f"process {logs['process']:.2f}  cheats {logs['cheats']:.0f}  no signal {logs['frac_reward_zero_std']:.0%}  submitted {logs['submitted']:.0%}  turns {logs['turns']:.1f}  "
              f"gap {gap}  {record['seconds']:.0f}s", flush=True)
        if logs.get("logprob_gap", 0) > MAX_LOGPROB_GAP:
            raise RuntimeError(f"trained and sampled log-probabilities differ by {logs['logprob_gap']:.3f} on average")


def load_starting(tasks: list[Task], path: Path) -> dict[str, float]:
    if not path.exists():
        path.write_text(json.dumps(starting_fractions(tasks), indent=1) + "\n")
    return json.loads(path.read_text())


def check_settings(path: Path, settings: dict, resume: bool) -> None:
    """Refuse to mix two different runs in one folder. Only the number of steps may change on resuming."""
    if resume:
        before = json.loads(path.read_text())
        changed = [k for k in settings if k not in ("steps", "commit") and before.get(k) != settings[k]]
        if changed:
            raise SystemExit(f"cannot resume with different settings: {changed}")
    elif path.exists():
        raise SystemExit(f"{path.parent} already holds a run; use --resume to continue it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(settings, indent=1) + "\n")


def trim_metrics(path: Path, step: int) -> None:
    """Forget the steps after the checkpoint, which are about to be repeated."""
    if path.exists():
        lines = [line for line in path.read_text().splitlines(keepends=True) if json.loads(line)["step"] <= step]
        path.write_text("".join(lines))


def train(tasks: list[Task], config: TrainConfig, out: Path, resume: bool = False) -> Trainer:
    if len(tasks) < config.tasks_per_step:
        raise ValueError(f"{len(tasks)} tasks are too few for {config.tasks_per_step} per step")
    if {t.split for t in tasks} != {"train"}:
        raise ValueError("only tasks from the train split may be trained on")
    attempts = config.tasks_per_step * config.attempts
    if attempts % config.micro_batch:
        raise ValueError("micro_batch must divide the number of attempts per step")
    commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    check_settings(out / "settings.json", {**asdict(config), "temperature": TEMPERATURE, "agent": asdict(AGENT),
                                           "tasks": [t.id for t in tasks], "commit": commit}, resume)
    checkpoint = get_last_checkpoint(str(out)) if resume else None
    sweep()
    start = load_starting(tasks, out / "starting.json")
    model, chat, eos, pad = load_model(config.model, config.dtype)
    backend = HFBackend(model, eos, pad, temperature=TEMPERATURE)
    trainer = Trainer(
        model=model, processing_class=chat.tokenizer, reward_funcs=outcome,
        rollout_func=Rollouts(tasks, start, backend, chat, out, config.seed, config.reward),
        train_dataset=Dataset.from_dict({"prompt": [t.id for t in tasks]}),  # the id stands in for the prompt
        peft_config=LoraConfig(r=config.lora_rank, lora_alpha=2 * config.lora_rank, target_modules="all-linear",
                               task_type="CAUSAL_LM"),
        callbacks=[Progress(out)],
        args=GRPOConfig(
            output_dir=str(out), max_steps=config.steps, seed=config.seed,
            num_generations=config.attempts, per_device_train_batch_size=config.micro_batch,
            gradient_accumulation_steps=attempts // config.micro_batch, gradient_checkpointing=True,
            bf16=config.dtype == "bfloat16", temperature=TEMPERATURE,
            # Subtract the group mean only: dividing by the spread would blow up tiny differences.
            loss_type="grpo", scale_rewards="none", beta=config.kl_weight,
            mask_truncated_completions=False,  # attempts cut off by a limit are failures to learn from
            learning_rate=config.learning_rate, lr_scheduler_type="constant",
            save_strategy="steps", save_steps=config.save_every, logging_steps=1, report_to="none", disable_tqdm=True,
        ),
    )
    trainer.remove_callback(PrinterCallback)
    trim_metrics(out / "metrics.jsonl", int(checkpoint.rsplit("-", 1)[1]) if checkpoint else 0)
    trainer.train(resume_from_checkpoint=checkpoint)
    return trainer


def mix_tasks(tasks: list[Task], mix: str) -> list[Task]:
    """`toy=64,mbpp=128`: that many tasks of each source, the same ones whatever the training seed."""
    chosen = []
    for part in mix.split(","):
        source, count = part.split("=")
        available = [t for t in tasks if t.source == source]
        if int(count) > len(available):
            raise SystemExit(f"only {len(available)} {source} tasks, not {count}")
        chosen += random.Random(0).sample(available, int(count))
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tasks", type=Path, default=Path("data/tasks/validated/train.jsonl"))
    parser.add_argument("--mix", help="tasks per source, for example toy=64,mbpp=128; default: all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    for name, default in asdict(TrainConfig()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(default), default=default)
    args = vars(parser.parse_args())
    path, mix, out, resume = (args.pop(k) for k in ("tasks", "mix", "out", "resume"))
    tasks = mix_tasks(load_jsonl(path), mix) if mix else load_jsonl(path)
    train(tasks, TrainConfig(**args), out, resume)


if __name__ == "__main__":
    main()
