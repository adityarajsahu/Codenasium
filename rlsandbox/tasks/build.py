"""Write the task splits to disk: python -m rlsandbox.tasks.build"""

import argparse
from collections import Counter
from pathlib import Path

from . import humaneval, mbpp, project, toy
from .schema import SPLITS, save_jsonl
from .splits import deduplicate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/tasks"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    mbpp_tasks, skipped = mbpp.load()
    humaneval_tasks, humaneval_skipped = humaneval.load()
    tasks = toy.generate(args.seed) + project.generate(args.seed) + mbpp_tasks + humaneval_tasks
    for task in tasks:
        task.validate()
    unique = deduplicate(tasks)

    for split in SPLITS:
        subset = [t for t in unique if t.split == split]
        save_jsonl(subset, args.out / f"{split}.jsonl")
        print(f"{split:10s} {len(subset):4d}  {dict(Counter(t.source for t in subset))}")
    print(f"skipped: MBPP {skipped}, HumanEval+ {humaneval_skipped}")
    kept = {t.id for t in unique}
    print("duplicates dropped:", dict(Counter((t.split, t.source) for t in tasks if t.id not in kept)))


if __name__ == "__main__":
    main()
