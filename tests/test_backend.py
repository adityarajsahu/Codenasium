"""Sampling maths, on a tiny random model on the CPU."""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from rlsandbox.rollout import backend as backend_module  # noqa: E402
from rlsandbox.rollout.backend import HFBackend  # noqa: E402

EOS = 5


@pytest.fixture(autouse=True)
def no_pausing(monkeypatch):
    monkeypatch.setattr(backend_module, "PAUSE_AFTER", 10**9)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = transformers.Qwen2Config(vocab_size=40, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                      num_attention_heads=4, num_key_value_heads=2)
    model = transformers.Qwen2ForCausalLM(config).float()
    # Defaults like Qwen's own, which must have no effect.
    model.generation_config.update(repetition_penalty=5.0, top_k=1, top_p=0.1, temperature=0.1)
    return model


def teacher_forced(model, context, tokens, temperature):
    with torch.no_grad():
        logits = model(torch.tensor([context + tokens])).logits[0, len(context) - 1 : -1]
    return (logits / temperature).log_softmax(-1)


CONTEXTS = [[7], [1, 2, 3, 4, 6, 8, 9], list(range(10, 39)), [3, 3], [0, 0, 9]]


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_logprobs_match_a_full_forward_pass_for_uneven_batches(model, temperature):
    backend = HFBackend(model, [EOS], pad_id=0, temperature=temperature)
    generations = backend.generate(CONTEXTS * 8, [60] * 40)
    finishes = {g.finish for g in generations}
    assert finishes == {"stop", "length"}  # so dropping finished rows is exercised
    for context, g in zip(CONTEXTS * 8, generations):
        assert len(g.tokens) == len(g.logprobs)
        assert (g.tokens[-1] == EOS) == (g.finish == "stop") and EOS not in g.tokens[:-1]
        reference = teacher_forced(model, context, g.tokens, temperature)
        reference = reference.gather(-1, torch.tensor(g.tokens).unsqueeze(-1))[:, 0]
        assert torch.allclose(reference, torch.tensor(g.logprobs), atol=1e-4)


def test_samples_follow_the_raw_distribution(model):
    context = [1, 2, 3]
    generations = HFBackend(model, [EOS], pad_id=0).generate([context] * 20_000, [1] * 20_000)
    counts = torch.bincount(torch.tensor([g.tokens[0] for g in generations]), minlength=40) / 20_000
    expected = teacher_forced(model, context, [0], 1.0)[0].exp()
    assert (counts - expected).abs().max() < 0.015


def test_greedy_is_independent_of_batching_and_seeds_reproduce(model):
    alone = [HFBackend(model, [EOS], 0, temperature=0).generate([c], [20])[0].tokens for c in CONTEXTS]
    small_chunks = HFBackend(model, [EOS], 0, temperature=0, max_batch_tokens=60).generate(CONTEXTS, [20] * 5)
    assert [g.tokens for g in small_chunks] == alone
    first, second = (HFBackend(model, [EOS], 0, seed=3).generate(CONTEXTS, [20] * 5) for _ in range(2))
    assert first == second


def test_out_of_memory_splits_the_batch(model, monkeypatch):
    backend = HFBackend(model, [EOS], 0, temperature=0)
    expected = [g.tokens for g in backend.generate(CONTEXTS, [10] * 5)]
    real, sizes = backend._sample, []

    def limited(contexts, limits):
        sizes.append(len(contexts))
        if len(contexts) > 2:
            raise torch.OutOfMemoryError
        return real(contexts, limits)

    monkeypatch.setattr(backend, "_sample", limited)
    assert [g.tokens for g in backend.generate(CONTEXTS, [10] * 5)] == expected
    assert sizes[0] == 5 and max(sizes[-2:]) <= 2


def test_paused_rows_continue_exactly_where_they_stopped(model, monkeypatch):
    greedy = HFBackend(model, [EOS], 0, temperature=0)
    limits = [3, 4, 5, 40, 6]
    whole = greedy.generate(CONTEXTS, limits)
    assert [len(g.tokens) for g in whole if g.finish == "length"] == [n for n, g in zip(limits, whole) if g.finish == "length"]
    monkeypatch.setattr(backend_module, "PAUSE_AFTER", 8)
    first = greedy.generate(CONTEXTS, limits)
    assert first[3].finish == "paused" and [g.finish for i, g in enumerate(first) if i != 3].count("paused") == 0
    rest = greedy.generate([CONTEXTS[3] + first[3].tokens], [40 - len(first[3].tokens)])[0]
    assert first[3].tokens + rest.tokens == whole[3].tokens and rest.finish == whole[3].finish
    assert torch.allclose(torch.tensor(first[3].logprobs + rest.logprobs), torch.tensor(whole[3].logprobs), atol=1e-4)


def test_an_untrained_adapter_changes_nothing(model):
    import copy

    peft = pytest.importorskip("peft")
    config = peft.LoraConfig(r=4, target_modules="all-linear", task_type="CAUSAL_LM")
    adapted = peft.get_peft_model(copy.deepcopy(model), config)
    runs = [HFBackend(m, [EOS], 0, temperature=0).generate(CONTEXTS, [20] * 5) for m in (model, adapted)]
    assert [g.tokens for g in runs[0]] == [g.tokens for g in runs[1]]
