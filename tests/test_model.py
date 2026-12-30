import torch

from model import GPT, GPTConfig


def tiny_model():
    config = GPTConfig(
        vocab_size=300,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    return GPT(config)


def test_model_forward_shapes_and_loss():
    model = tiny_model()
    tokens = torch.randint(0, 300, (2, 8))
    targets = torch.randint(0, 300, (2, 8))
    logits, loss = model(tokens, targets=targets)
    assert logits.shape == (2, 8, 300)
    assert loss is not None and torch.isfinite(loss)


def test_model_loss_supports_masked_labels():
    model = tiny_model()
    tokens = torch.randint(0, 300, (2, 8))
    targets = torch.full((2, 8), -100, dtype=torch.long)
    targets[:, -1] = torch.randint(0, 300, (2,))
    _, loss = model(tokens, targets=targets)
    assert loss is not None and torch.isfinite(loss)


def test_causal_attention_does_not_depend_on_future_tokens():
    torch.manual_seed(7)
    model = tiny_model().eval()
    left = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    right = torch.tensor([[1, 2, 3, 90, 91, 92, 93, 94]])
    left_logits, _ = model(left, targets=left)
    right_logits, _ = model(right, targets=right)
    assert torch.allclose(left_logits[:, :3], right_logits[:, :3], atol=1e-6)


def test_generation_never_exceeds_model_context_window():
    model = tiny_model().eval()
    prompt = torch.tensor([[1, 2, 3]])
    generated = model.generate(prompt, max_new_tokens=20, top_k=5)
    assert generated.shape == (1, 23)
    assert generated.shape[1] > model.config.block_size


def test_gpt_generate_temperature_zero_uses_greedy_argmax():
    model = tiny_model().eval()

    def fixed_logits(input_ids, targets=None):
        logits = torch.zeros(
            (input_ids.shape[0], 1, model.config.vocab_size),
            device=input_ids.device,
        )
        logits[:, :, 17] = 1.0
        return logits, None

    model.forward = fixed_logits
    prompt = torch.tensor([[1, 2, 3]])
    generated = model.generate(
        prompt,
        max_new_tokens=3,
        temperature=0,
        top_k=0,
    )
    assert generated[:, -3:].tolist() == [[17, 17, 17]]


def test_gpt_generate_rejects_invalid_temperature_and_top_k():
    import pytest

    model = tiny_model().eval()
    prompt = torch.tensor([[1, 2]])
    for temperature in (float("nan"), float("inf"), -0.1):
        with pytest.raises(ValueError, match="temperature must be finite"):
            model.generate(prompt, max_new_tokens=1, temperature=temperature)

    with pytest.raises(ValueError, match="top_k"):
        model.generate(prompt, max_new_tokens=1, top_k=-1)


def test_gpt_generate_zero_tokens_is_a_no_op_and_top_k_zero_disables_filter():
    model = tiny_model().eval()
    prompt = torch.tensor([[1, 2, 3]])
    unchanged = model.generate(prompt, max_new_tokens=0)
    assert torch.equal(unchanged, prompt)

    generated = model.generate(
        prompt,
        max_new_tokens=2,
        temperature=0.8,
        top_k=0,
    )
    assert generated.shape == (1, 5)


def test_model_rejects_all_masked_targets_instead_of_returning_nan():
    import pytest

    model = tiny_model()
    tokens = torch.randint(0, 300, (2, 8))
    labels = torch.full_like(tokens, -100)
    with pytest.raises(ValueError, match="no supervised positions"):
        model(tokens, targets=labels)


def test_causal_masks_are_boolean_and_not_persisted_in_state_dict():
    model = tiny_model()

    assert model.transformer["h"][0].attn.mask.dtype == torch.bool
    assert not any(key.endswith(".attn.mask") for key in model.state_dict())
