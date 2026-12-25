"""The full record of one attempt."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..reward import CaseResult, Verdict

# How an attempt can end. "infra" means the machine failed, so the attempt must not be scored.
END_REASONS = ("submitted", "turn_limit", "token_budget", "no_tool_calls", "end_of_text", "sandbox_died", "infra")


@dataclass
class Turn:
    start: int  # this turn's tokens are completion_ids[start:end]
    end: int
    finish: str  # "stop" (the model ended its turn) or "length" (cut at the turn limit)
    text: str
    calls: int  # well-formed tool calls
    malformed: int


@dataclass
class Episode:
    task_id: str
    prompt_ids: list[int]
    completion_ids: list[int] = field(default_factory=list)
    env_mask: list[int] = field(default_factory=list)  # 1 = the model's token, 0 = tool output and formatting
    logprobs: list[float] = field(default_factory=list)  # 0.0 where env_mask is 0
    turns: list[Turn] = field(default_factory=list)
    tool_log: list[dict] = field(default_factory=list)
    end_reason: str = ""
    error: str = ""
    files: dict[str, str] | None = None  # final workspace, None if it could not be exported
    verdict: Verdict | None = None
    metadata: dict = field(default_factory=dict)

    def add_model(self, tokens: list[int], logprobs: list[float]) -> None:
        self.completion_ids += tokens
        self.env_mask += [1] * len(tokens)
        self.logprobs += logprobs

    def add_environment(self, tokens: list[int]) -> None:
        self.completion_ids += tokens
        self.env_mask += [0] * len(tokens)
        self.logprobs += [0.0] * len(tokens)

    @property
    def context(self) -> list[int]:
        return self.prompt_ids + self.completion_ids

    @classmethod
    def from_dict(cls, data: dict) -> "Episode":
        verdict = data["verdict"]
        if verdict is not None:
            verdict = Verdict(**{**verdict, "cases": tuple(CaseResult(**c) for c in verdict["cases"])})
        return cls(**{**data, "verdict": verdict, "turns": [Turn(**t) for t in data["turns"]]})


def save_episodes(episodes: list[Episode], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(asdict(e)) + "\n" for e in episodes))


def load_episodes(path: Path) -> list[Episode]:
    with path.open() as handle:
        return [Episode.from_dict(json.loads(line)) for line in handle]


def as_trl(episodes: list[Episode]) -> dict[str, list]:
    """What TRL's `rollout_func` must return, one entry per prompt, in the same order."""
    return {
        "prompt_ids": [e.prompt_ids for e in episodes],
        "completion_ids": [e.completion_ids for e in episodes],
        "env_mask": [e.env_mask for e in episodes],
        "logprobs": [e.logprobs for e in episodes],
        "episode": episodes,  # forwarded to the reward function
    }
