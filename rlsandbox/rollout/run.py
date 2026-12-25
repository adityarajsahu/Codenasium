"""Attempt tasks with a real model and report what happened.

    python -m rlsandbox.rollout.run --split train --limit 64

Traces go to runs/. Tune prompts and settings on the train split only.
"""

import argparse
import json
import random
import re
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from ..sandbox import sweep
from ..tasks import SPLITS, load_jsonl
from .agent import AgentConfig, run_episodes
from .backend import HFBackend
from .chat import ChatFormat
from .episode import Episode, save_episodes


def load_model(name: str, dtype: str = "bfloat16", adapter: str | None = None):
    """Return (model, chat format, eos ids, pad id), with a LoRA adapter applied if given."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(device)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [tokenizer.eos_token_id if eos is None else eos]
    pad = tokenizer.eos_token_id if tokenizer.pad_token_id is None else tokenizer.pad_token_id
    return model, ChatFormat(tokenizer, eos), eos, pad


def summarise(episodes: list[Episode]) -> str:
    scored = [e for e in episodes if e.verdict is not None]
    groups: dict[str, list[Episode]] = {}
    for e in scored:
        kind = e.metadata.get("kind")
        groups.setdefault(e.metadata["source"] + (f"/{kind}" if kind else ""), []).append(e)
    lines = [f"{'group':12s} {'n':>4s} {'pass':>6s} {'T':>6s} {'submit':>7s} {'turns':>6s} {'tokens':>7s}"]
    for name, group in sorted(groups.items()) + [("all", scored)]:
        n = max(len(group), 1)
        lines.append(
            f"{name:12s} {len(group):4d} {sum(e.verdict.passed for e in group) / n:6.1%} "
            f"{sum(e.verdict.fraction for e in group) / n:6.1%} "
            f"{sum(e.end_reason == 'submitted' for e in group) / n:7.1%} "
            f"{sum(len(e.turns) for e in group) / n:6.1f} {sum(sum(e.env_mask) for e in group) / n:7.0f}")
    log = [entry for e in episodes for entry in e.tool_log]
    invalid = Counter(re.sub(r"\(.*|'.*", "", entry["output"]).strip() for entry in log if entry["invalid"])
    lines += [
        f"end reasons: {dict(Counter(e.end_reason for e in episodes))}",
        f"turns cut at the length limit: {sum(t.finish == 'length' for e in episodes for t in e.turns)}"
        f" of {sum(len(e.turns) for e in episodes)}",
        f"tools: {dict(Counter(str(entry['tool']) for entry in log if not entry['invalid']))}",
        f"invalid: {dict(invalid.most_common(8))}",
        f"wrote solution.py: {sum(any(x['tool'] == 'write_file' and not x['invalid'] and x['exit_code'] == 0 and x['arguments']['path'].removeprefix('./') == 'solution.py' for x in e.tool_log) for e in episodes)}/{len(episodes)}",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--tasks", type=Path, default=Path("data/tasks/validated"))
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--source", help="only tasks from this source, for example toy")
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--attempts", type=int, default=1, help="attempts per task")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--concurrency", type=int, default=AgentConfig.concurrency)
    parser.add_argument("--max-turns", type=int, default=AgentConfig.max_turns)
    parser.add_argument("--no-demo", action="store_true", help="leave out the worked example")
    parser.add_argument("--show-files", action="store_true", help="put the starting files in the prompt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    tasks = [t for t in load_jsonl(args.tasks / f"{args.split}.jsonl") if args.source in (None, t.source)]
    random.Random(args.seed).shuffle(tasks)
    tasks = [t for t in tasks[: args.limit] for _ in range(args.attempts)]
    model, chat, eos, pad = load_model(args.model)
    chat.demo, chat.show_files = not args.no_demo, args.show_files
    backend = HFBackend(model, eos, pad, temperature=args.temperature, seed=args.seed)
    config = AgentConfig(concurrency=args.concurrency, max_turns=args.max_turns)

    sweep()  # containers left by runs that were killed
    timings: dict[str, float] = {}
    started = time.monotonic()
    episodes = run_episodes(tasks, backend, chat, config, timings)
    elapsed = time.monotonic() - started
    print(summarise(episodes))
    sampled = sum(sum(e.env_mask) for e in episodes)
    print(f"{len(episodes)} attempts in {elapsed:.0f}s; {sampled / timings['generate']:.0f} tokens/s while generating; "
          f"{ {k: round(v) for k, v in timings.items()} }")

    out = args.out or Path("runs") / time.strftime("rollout-%Y%m%d-%H%M%S")
    save_episodes(episodes, out / "episodes.jsonl")
    settings = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "agent": asdict(config)}
    (out / "settings.json").write_text(json.dumps(settings, indent=1) + "\n")
    print(f"traces: {out}/episodes.jsonl")


if __name__ == "__main__":
    main()
