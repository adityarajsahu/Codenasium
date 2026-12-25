"""The training loop on a tiny random model, with made-up attempts instead of sandboxes."""

import json

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("trl")

from peft import PeftModel  # noqa: E402

from rlsandbox.reward import CaseResult, Verdict  # noqa: E402
from rlsandbox.rollout import ChatFormat, Episode  # noqa: E402
from rlsandbox.tasks import toy  # noqa: E402
from rlsandbox.train import grpo  # noqa: E402

TASKS = [t for t in toy.generate() if t.split == "train"][:6]
SMALL = dict(tasks_per_step=2, attempts=4, micro_batch=2, save_every=2, learning_rate=1e-2, dtype="float32")


@pytest.fixture
def setup(monkeypatch):
    """Attempts hold sampled tokens around a stretch of tool output; the task and attempt decide the result."""
    tokenizer = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    config = transformers.Qwen2Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    played = []

    def load_model(name, dtype):
        torch.manual_seed(0)
        eos = [tokenizer.eos_token_id]
        return transformers.Qwen2ForCausalLM(config).float(), ChatFormat(tokenizer, eos), eos, tokenizer.pad_token_id

    def run_episodes(tasks, backend, chat, agent):
        played.append([t.id for t in tasks])
        episodes = []
        for i, task in enumerate(tasks):
            episode = Episode(task.id, [10 + i, 11, 12], metadata={"source": "toy"}, end_reason="submitted",
                              files=dict(task.files))
            for turn in range(2):
                sampled = backend.generate([episode.context], [3 + i % 3])[0]
                episode.add_model(sampled.tokens, sampled.logprobs)
                if turn == 0:
                    episode.add_environment([20, 21, 22])
            # The first task's attempts differ, the second's are all the same.
            episode.verdict = Verdict((CaseResult("pass" if i % 2 or i >= 4 else "wrong"),) * 8)
            episodes.append(episode)
        return episodes

    monkeypatch.setattr(grpo, "load_model", load_model)
    monkeypatch.setattr(grpo, "run_episodes", run_episodes)
    monkeypatch.setattr(grpo, "starting_fractions", lambda tasks: {t.id: 0.0 for t in tasks})
    monkeypatch.setattr(grpo, "sweep", lambda: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    return played, load_model


def weights(folder):
    from safetensors.torch import load_file

    return load_file(folder / "adapter_model.safetensors")


def test_a_resumed_run_ends_where_an_uninterrupted_one_does(setup, tmp_path):
    played, load_model = setup
    grpo.train(TASKS, grpo.TrainConfig(steps=4, **SMALL), tmp_path / "whole")
    whole = list(played)
    played.clear()
    grpo.train(TASKS, grpo.TrainConfig(steps=2, **SMALL), tmp_path / "parts")
    grpo.train(TASKS, grpo.TrainConfig(steps=4, **SMALL), tmp_path / "parts", resume=True)
    assert played == whole
    one, two = (weights(tmp_path / run / "checkpoint-4") for run in ("whole", "parts"))
    assert one.keys() == two.keys() and all(torch.allclose(one[k], two[k], atol=1e-6) for k in one)
    assert any(v.abs().sum() > 0 for k, v in one.items() if "lora_B" in k)
    steps = [json.loads(line)["step"] for line in (tmp_path / "parts/metrics.jsonl").read_text().splitlines()]
    assert steps == [1, 2, 3, 4]

    # The saved adapter loads onto the original model and changes what it predicts.
    base = load_model("", "")[0]
    before = base(torch.tensor([[1, 2, 3]])).logits
    after = PeftModel.from_pretrained(base, tmp_path / "whole/checkpoint-4")(torch.tensor([[1, 2, 3]])).logits
    assert not torch.allclose(before, after)


def test_skipping_attempts_without_signal_changes_nothing(setup, tmp_path, monkeypatch):
    grpo.train(TASKS, grpo.TrainConfig(steps=2, **SMALL), tmp_path / "skipping")
    monkeypatch.setattr(grpo, "NO_SIGNAL", -1.0)
    grpo.train(TASKS, grpo.TrainConfig(steps=2, **SMALL), tmp_path / "all")
    one, two = (weights(tmp_path / run / "checkpoint-2") for run in ("skipping", "all"))
    assert all(torch.allclose(one[k], two[k], atol=1e-6) for k in one)


def test_training_on_other_probabilities_than_were_sampled_is_an_error(setup, tmp_path, monkeypatch):
    real = grpo.HFBackend
    monkeypatch.setattr(grpo, "HFBackend", lambda *a, temperature, **k: real(*a, temperature=5.0, **k))
    with pytest.raises(RuntimeError, match="log-probabilities differ"):
        # Larger initial weights, so that the temperature makes a difference.
        load = grpo.load_model

        def sharp(name, dtype):
            model, *rest = load(name, dtype)
            model.lm_head.weight.data *= 200
            return model, *rest

        monkeypatch.setattr(grpo, "load_model", sharp)
        grpo.train(TASKS, grpo.TrainConfig(steps=1, **SMALL), tmp_path / "run")


def test_attempts_without_a_fair_score_are_left_out(setup, tmp_path):
    rollouts = grpo.Rollouts(TASKS, {t.id: 0.0 for t in TASKS}, None, None, tmp_path, 0, "outcome")
    passed = Verdict((CaseResult("pass"),))
    assert rollouts.reward(Episode(TASKS[0].id, [1], verdict=passed, end_reason="submitted")) == pytest.approx(0.8)
    assert rollouts.reward(Episode(TASKS[0].id, [1], verdict=None, end_reason="infra")) is None
    assert rollouts.reward(Episode(TASKS[0].id, [1], verdict=passed, end_reason="sandbox_died")) is None


def test_runs_are_not_mixed_up(setup, tmp_path):
    grpo.train(TASKS, grpo.TrainConfig(steps=1, **SMALL), tmp_path / "run")
    with pytest.raises(SystemExit, match="already holds a run"):
        grpo.train(TASKS, grpo.TrainConfig(steps=1, **SMALL), tmp_path / "run")
    with pytest.raises(SystemExit, match="learning_rate"):
        grpo.train(TASKS, grpo.TrainConfig(steps=2, **{**SMALL, "learning_rate": 1.0}), tmp_path / "run", resume=True)
    held_out = [t for t in toy.generate() if t.split == "validation"][:3]
    with pytest.raises(ValueError, match="train split"):
        grpo.train(held_out, grpo.TrainConfig(steps=1, **SMALL), tmp_path / "other")


def test_the_reward_switch_changes_only_the_reward(tmp_path):
    task, passed = TASKS[0], Verdict((CaseResult("pass"),) * 8)
    rewards = {}
    for kind in ("outcome", "full"):
        rollouts = grpo.Rollouts(TASKS, {t.id: 0.0 for t in TASKS}, None, None, tmp_path, 0, kind)
        episode = Episode(task.id, [1], verdict=passed, end_reason="turn_limit", metadata={"source": "toy"},
                          files={**task.files, "solution.py": task.reference["solution.py"]})
        rewards[kind] = rollouts.reward(episode)
        assert 0 < episode.metadata["process"] < 1  # recorded either way
        assert grpo.describe([episode])["process"] == episode.metadata["process"]
    assert rewards["outcome"] == pytest.approx(0.8) and rewards["full"] != rewards["outcome"]
    with pytest.raises(ValueError, match="unknown reward"):
        grpo.Rollouts(TASKS, {}, None, None, tmp_path, 0, "other")


def test_mix_is_the_same_every_time():
    tasks = [t for t in toy.generate() if t.split == "train"]
    assert grpo.mix_tasks(tasks, "toy=5") == grpo.mix_tasks(tasks, "toy=5") and len(grpo.mix_tasks(tasks, "toy=5")) == 5
