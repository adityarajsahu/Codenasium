"""Measure a model: python -m rlsandbox.eval.evaluate --split validation --out runs/base-a

The settings are fixed here so that every measurement is taken the same way. Validation is for
choosing checkpoints. The test split is only for the final before-and-after comparison.
"""

import argparse
import hashlib
import json
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path

from ..reward import verifier, verify
from ..rollout import AgentConfig, Backend, ChatFormat, Episode, load_episodes, run_episodes, save_episodes
from ..sandbox import sweep
from ..tasks import SPLITS, Task, load_jsonl

# Chosen on training tasks (docs/part5-evaluation.md). Training must sample at the same temperature.
AGENT = AgentConfig(concurrency=64, max_turns=6)
TEMPERATURE = 0.7
ATTEMPTS = 4
MACHINE_RETRIES = 3


def evaluate(tasks: list[Task], backend: Backend, chat: ChatFormat, attempts: int = ATTEMPTS,
             config: AgentConfig = AGENT, timings: dict[str, float] | None = None) -> list[Episode]:
    """Attempt every task `attempts` times. Machine failures are repeated, so no task is ever left out."""
    todo = [task for task in tasks for _ in range(attempts)]
    episodes = run_episodes(todo, backend, chat, config, timings)
    for _ in range(MACHINE_RETRIES):
        failed = [i for i, e in enumerate(episodes) if e.end_reason == "infra"]
        if not failed:
            break
        for i, episode in zip(failed, run_episodes([todo[i] for i in failed], backend, chat, config, timings)):
            episodes[i] = episode
    else:
        if any(e.end_reason == "infra" for e in episodes):
            raise RuntimeError(f"attempts still failing for machine reasons: {episodes[failed[0]].error}")
    for task, episode in zip(todo, episodes):
        # Verification may have died because the host was busy, so repeat it once on its own.
        if episode.verdict.failure == "sandbox died" and episode.files is not None:
            episode.verdict = verify(task, episode.files)
    return episodes


def _hash(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:16]


# These may differ between two runs that are compared; everything else must be equal.
FREE = {"adapter", "seed", "commit", "uncommitted", "date", "seconds"}


def _agent_code() -> str:
    """Covers how attempts are run, so a change to the loop or the tools is not mistaken for a better model."""
    package = Path(__file__).parent.parent
    files = sorted([*(package / "rollout").glob("*.py"), *(package / "sandbox").glob("*.py")])
    return _hash({str(f.relative_to(package)): f.read_text() for f in files})


def _revision(name: str) -> str | None:
    """The commit of a model in the local Hugging Face cache; None for a plain folder."""
    from transformers.utils import cached_file

    parts = Path(cached_file(name, "config.json", local_files_only=True)).parts
    return parts[parts.index("snapshots") + 1] if "snapshots" in parts else None


def describe_run(tasks: list[Task], chat: ChatFormat, model, *, adapter: str | None, seed: int, attempts: int,
                 temperature: float, config: AgentConfig) -> dict:
    """Everything that could change the numbers."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(Path(__file__).parent), *args], capture_output=True, text=True).stdout.strip()

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return {
        "model": base.config._name_or_path, "revision": _revision(base.config._name_or_path),
        "dtype": str(base.dtype), "adapter": adapter,
        "tasks": _hash([asdict(t) for t in tasks]), "task_count": len(tasks), "attempts": attempts,
        "prompts": _hash([chat.start(t) for t in tasks]),  # covers the prompt text, template and tokenizer
        "verifier": _hash(Path(verifier.__file__).read_text()),
        "agent_code": _agent_code(),
        "agent": asdict(replace(config, concurrency=0, verifiers=0)), "temperature": temperature,
        "seed": seed, "commit": git("rev-parse", "HEAD"), "uncommitted": bool(git("status", "--porcelain")),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def mismatches(one: dict, two: dict) -> dict[str, tuple]:
    keys = (one.keys() | two.keys()) - FREE
    return {k: (one.get(k), two.get(k)) for k in sorted(keys) if one.get(k) != two.get(k)}


def save_run(path: Path, episodes: list[Episode], info: dict) -> None:
    save_episodes(episodes, path / "episodes.jsonl")
    (path / "run.json").write_text(json.dumps(info, indent=1) + "\n")


def load_run(path: Path) -> tuple[list[Episode], dict]:
    return load_episodes(path / "episodes.jsonl"), json.loads((path / "run.json").read_text())


def main() -> None:
    from ..rollout.backend import HFBackend
    from ..rollout.run import load_model, summarise

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--adapter", help="folder of a trained LoRA adapter")
    parser.add_argument("--tasks", type=Path, default=Path("data/tasks/validated"))
    parser.add_argument("--split", choices=SPLITS, default="validation")
    parser.add_argument("--attempts", type=int, default=ATTEMPTS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if (args.out / "run.json").exists():
        raise SystemExit(f"{args.out} already holds a run")

    sweep()
    tasks = load_jsonl(args.tasks / f"{args.split}.jsonl")
    model, chat, eos, pad = load_model(args.model, adapter=args.adapter)
    backend = HFBackend(model, eos, pad, temperature=TEMPERATURE, seed=args.seed)
    info = describe_run(tasks, chat, model, adapter=args.adapter, seed=args.seed, attempts=args.attempts,
                        temperature=TEMPERATURE, config=AGENT)
    started = time.monotonic()
    episodes = evaluate(tasks, backend, chat, args.attempts)
    info["seconds"] = round(time.monotonic() - started)
    save_run(args.out, episodes, info)
    print(summarise(episodes))
    print(f"{len(episodes)} attempts in {info['seconds']}s, saved to {args.out}")


if __name__ == "__main__":
    main()
