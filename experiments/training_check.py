"""Two real training steps: python experiments/training_check.py pool.jsonl [--micro-batch 4 ...]

Reports time and memory per step, and checks that the saved adapter, loaded the way evaluation loads
it, predicts the same as the model in the trainer, and that evaluation sees the same base model as the baseline.
"""

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

import torch

from rlsandbox.eval.evaluate import AGENT, TEMPERATURE, describe_run
from rlsandbox.rollout import load_episodes
from rlsandbox.rollout.run import load_model
from rlsandbox.tasks import load_jsonl
from rlsandbox.train.grpo import TrainConfig, train

parser = argparse.ArgumentParser()
parser.add_argument("tasks", type=Path)
parser.add_argument("--micro-batch", type=int, default=1)
parser.add_argument("--kl-weight", type=float, default=0.0)
parser.add_argument("--learning-rate", type=float, default=1e-4)
parser.add_argument("--tasks-per-step", type=int, default=2)
parser.add_argument("--attempts", type=int, default=4)
parser.add_argument("--dtype", default="bfloat16")
args = vars(parser.parse_args())
tasks = load_jsonl(args.pop("tasks"))


def logps(model, ids, autocast=False):
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=autocast):
        return model(torch.tensor([ids], device=model.device)).logits[0].float().log_softmax(-1).cpu()


with tempfile.TemporaryDirectory() as folder:
    out = Path(folder) / "run"
    torch.cuda.reset_peak_memory_stats()
    trainer = train(tasks, TrainConfig(steps=2, save_every=2, **args), out)
    print(f"peak memory {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
    for line in (out / "metrics.jsonl").read_text().splitlines():
        m = json.loads(line)
        print({k: round(m[k], 4) for k in ("step", "seconds", "rollout_seconds", "loss", "grad_norm", "logprob_gap", "entropy", "sandbox_died")}
              | {"kl": m.get("kl")})
    context = load_episodes(out / "episodes/step-00001.jsonl")[0].context
    model = trainer.accelerator.unwrap_model(trainer.model)
    inside = logps(model, context)
    types = Counter((("lora" if "lora" in n else "base"), str(p.dtype)) for n, p in model.named_parameters())
    with model.disable_adapter():
        original = logps(model, context)
    del trainer, model
    torch.cuda.empty_cache()
    loaded, chat, *_ = load_model(TrainConfig.model, args["dtype"], adapter=str(out / "checkpoint-2"))
    again = logps(loaded, context)
    print("same data types after reloading:", types == Counter(
        (("lora" if "lora" in n else "base"), str(p.dtype)) for n, p in loaded.named_parameters()), dict(types))
    after = torch.tensor(context[1:])
    others = [("after reloading", again), ("made by training", original)]
    if args["dtype"] == "bfloat16":  # the trainer runs under autocast and swaps in fused kernels, which round differently
        loaded.get_base_model().set_use_kernels(True)
        others.append(("after reloading, computed like the trainer", logps(loaded, context, autocast=True)))
    for name, other in others:
        actual = (inside - other)[:-1].gather(-1, after[:, None]).abs()
        print(f"difference {name}: any token, log-prob {(inside - other).abs().max():.4f}; any token, probability "
              f"{(inside.exp() - other.exp()).abs().max():.4f}; the text's own tokens, mean log-prob {actual.mean():.4f}")
    info = describe_run(tasks, chat, loaded, adapter="x", seed=0, attempts=4, temperature=TEMPERATURE, config=AGENT)
    baseline = json.loads(Path("runs/baseline-val-0/run.json").read_text())
    print("differs from the baseline in:", sorted(k for k in info if info[k] != baseline.get(k)))
