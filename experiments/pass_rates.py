"""How many tasks have both passing and failing attempts? python experiments/pass_rates.py runs/signal24

GRPO learns only from groups whose attempts score differently.
"""

import sys
from collections import Counter, defaultdict
from pathlib import Path

from rlsandbox.rollout import load_episodes

groups = defaultdict(list)
for episode in load_episodes(Path(sys.argv[1]) / "episodes.jsonl"):
    if episode.verdict:
        kind = episode.metadata.get("kind")
        groups[(episode.metadata["source"] + (f"/{kind}" if kind else ""), episode.task_id)].append(episode.verdict)
counts = defaultdict(Counter)
for (group, task), verdicts in sorted(groups.items()):
    passed = sum(v.passed for v in verdicts)
    print(f"{task:28s} {passed}/{len(verdicts)} passed, partial scores {sorted({round(v.fraction, 2) for v in verdicts})}")
    same = len({(v.passed, v.fraction) for v in verdicts}) == 1
    label = "mixed" if 0 < passed < len(verdicts) else "no signal" if same else "partial credit only"
    counts[group][label] += 1
for group, labels in counts.items():
    print(group, dict(labels))
