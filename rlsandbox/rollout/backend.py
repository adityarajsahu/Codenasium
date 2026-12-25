"""Where the model's tokens come from."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class Generation:
    tokens: list[int]  # includes the end token when finish is "stop"
    logprobs: list[float]
    finish: str  # "stop", "length", or "paused": unfinished, to be continued with these tokens in the context


class Backend(Protocol):
    def generate(self, contexts: list[list[int]], limits: list[int]) -> list[Generation]:
        """Continue each context by at most `limits[i]` tokens."""
        ...


# A step costs about the same for one row as for many, so a few long turns should not hold up the rest.
PAUSE_AFTER, PAUSE_SHARE = 32, 0.25


class HFBackend:
    """In-process sampling from a Transformers model.

    Uses its own loop because `model.generate` applies the model's default repetition penalty,
    top-k and top-p, which the trainer cannot reproduce. Here a token is drawn from
    softmax(logits / temperature), the same distribution TRL trains on, and only the sampled
    token's log-probability is kept.
    """

    def __init__(self, model, eos_ids: list[int], pad_id: int, temperature: float = 1.0, seed: int = 0,
                 max_batch_tokens: int = 65_536):
        import torch

        self.torch, self.model = torch, model
        self.eos_ids, self.pad_id = set(eos_ids), pad_id
        self.temperature = temperature  # 0 means greedy
        self.max_batch_tokens = max_batch_tokens
        self.random = torch.Generator(device=model.device).manual_seed(seed)

    def generate(self, contexts: list[list[int]], limits: list[int]) -> list[Generation]:
        longest = max(limits)
        order = sorted(range(len(contexts)), key=lambda i: len(contexts[i]))
        chunks: list[list[int]] = []
        for i in order:  # ascending length, so row i sets the padded width of its chunk
            if chunks and (len(chunks[-1]) + 1) * (len(contexts[i]) + longest) <= self.max_batch_tokens:
                chunks[-1].append(i)
            else:
                chunks.append([i])
        results: dict[int, Generation] = {}
        was_training = self.model.training
        self.model.eval()
        try:
            while chunks:
                chunk = chunks.pop()
                try:
                    sampled = self._sample([contexts[i] for i in chunk], [limits[i] for i in chunk])
                except self.torch.OutOfMemoryError:
                    if len(chunk) == 1:
                        raise
                    sampled = None  # retry below, once the exception no longer holds on to tensors
                if sampled is None:
                    self.torch.cuda.empty_cache()
                    self.max_batch_tokens = self.max_batch_tokens * 3 // 4
                    half = len(chunk) // 2
                    chunks += [chunk[:half], chunk[half:]]
                else:
                    results.update(zip(chunk, sampled))
        finally:
            self.model.train(was_training)
        return [results[i] for i in range(len(contexts))]

    def _sample(self, contexts: list[list[int]], limits: list[int]) -> list[Generation]:
        torch = self.torch
        width = max(map(len, contexts))
        device = self.model.device
        ids = torch.tensor([[self.pad_id] * (width - len(c)) + c for c in contexts], device=device)
        mask = torch.tensor([[0] * (width - len(c)) + [1] * len(c) for c in contexts], device=device)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)
        tokens: list[list[int]] = [[] for _ in contexts]
        logprobs: list[list[float]] = [[] for _ in contexts]
        rows = list(range(len(contexts)))  # which context each batch row belongs to
        finish = ["paused"] * len(contexts)
        cache = None
        with torch.no_grad():
            for step in range(1, max(limits) + 1):
                out = self.model(input_ids=ids, attention_mask=mask, position_ids=positions,
                                 cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.cache
                logps = (out.logits[:, -1].float() / (self.temperature or 1.0)).log_softmax(-1)
                if self.temperature:
                    ids = torch.multinomial(logps.exp(), 1, generator=self.random)
                else:
                    ids = logps.argmax(-1, keepdim=True)
                chosen = logps.gather(-1, ids)[:, 0].tolist()
                for row, token, logp in zip(rows, ids[:, 0].tolist(), chosen):
                    if finish[row] == "paused":
                        tokens[row].append(token)
                        logprobs[row].append(logp)
                        if token in self.eos_ids:
                            finish[row] = "stop"
                        elif step == limits[row]:
                            finish[row] = "length"
                keep = [i for i, row in enumerate(rows) if finish[row] == "paused"]
                if not keep or (step >= PAUSE_AFTER and len(keep) <= PAUSE_SHARE * len(contexts)):
                    break
                positions = positions[:, -1:] + 1
                mask = torch.cat([mask, mask.new_ones(len(rows), 1)], dim=1)
                if len(keep) <= 0.75 * len(rows):  # stop computing rows that have finished
                    index = torch.tensor(keep, device=device)
                    ids, mask, positions = ids[index], mask[index], positions[index]
                    cache.batch_select_indices(index)
                    rows = [rows[i] for i in keep]
        return [Generation(*row) for row in zip(tokens, logprobs, finish)]
