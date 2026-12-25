"""Can the model solve tasks once it has seen the files? python experiments/ceiling.py tasks.jsonl [--adapter folder]

Puts the starting files in the prompt, so only the coding is left, not the looking. Tasks that stay
unsolved here are too hard for the model, and no reward for looking around can help with them.
"""

import argparse
from collections import defaultdict
from pathlib import Path

from rlsandbox.rollout import AgentConfig, run_episodes
from rlsandbox.rollout.backend import HFBackend
from rlsandbox.rollout.run import load_model
from rlsandbox.tasks import load_jsonl

parser = argparse.ArgumentParser()
parser.add_argument("tasks", type=Path)
parser.add_argument("--adapter")
parser.add_argument("--attempts", type=int, default=2)
parser.add_argument("--max-turns", type=int, default=2)
args = parser.parse_args()
tasks = [t for t in load_jsonl(args.tasks) for _ in range(args.attempts)]
model, chat, eos, pad = load_model("Qwen/Qwen2.5-0.5B-Instruct", adapter=args.adapter)
chat.show_files = True
episodes = run_episodes(tasks, HFBackend(model, eos, pad, temperature=0.7), chat, AgentConfig(concurrency=64, max_turns=args.max_turns))
groups, example = defaultdict(list), {}
for task, e in zip(tasks, episodes):
    key = f"{task.source}/{task.metadata.get('kind')}/{task.id.rsplit('_', 1)[-1] if task.source == 'project' else ''}"
    groups[key].append(e.verdict)
    if not e.verdict.passed:
        example[key] = (e.files or {}).get("solution.py", "")
for key, verdicts in sorted(groups.items()):
    print(f"{key:26s} solved {sum(v.passed for v in verdicts)}/{len(verdicts)}  T {sum(v.fraction for v in verdicts) / len(verdicts):.0%}")
    print("      a failure:", repr(example.get(key, ""))[:260])
