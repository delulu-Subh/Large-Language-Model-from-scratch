import pytest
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


def test_causal_attention_does_not_depend_on_future_tokens(preserve_global_rng_state):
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


def test_gpt_generate_temperature_zero_uses_greedy_argmax(monkeypatch):
    model = tiny_model().eval()
    cached_input_lengths = []

    def fixed_logits(input_ids, past_key_values=None):
        cached_input_lengths.append(input_ids.shape[1])
        logits = torch.zeros(
            (input_ids.shape[0], 1, model.config.vocab_size),
            device=input_ids.device,
        )
        logits[:, :, 17] = 1.0

        past_length = (
            0
            if past_key_values is None
            else past_key_values[0][0].shape[-2]
        )
        cache_length = past_length + input_ids.shape[1]
        cache_shape = (
            input_ids.shape[0],
            model.config.n_head,
            cache_length,
            model.config.n_embd // model.config.n_head,
        )
        key = torch.zeros(cache_shape, device=input_ids.device)
        value = torch.zeros_like(key)
        return logits, ((key, value),)

    monkeypatch.setattr(model, "forward_cached", fixed_logits)
    prompt = torch.tensor([[1, 2, 3]])
    generated = model.generate(
        prompt,
        max_new_tokens=3,
        temperature=0,
        top_k=0,
    )
    assert generated[:, -3:].tolist() == [[17, 17, 17]]
    assert cached_input_lengths == [3, 1, 1]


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


def test_generation_requires_eval_mode():
    model = tiny_model().train()
    with pytest.raises(RuntimeError, match=r"model.eval\(\)"):
        model.generate(torch.tensor([[1, 2]]), max_new_tokens=1)


def test_generation_stops_when_eos_is_emitted(monkeypatch):
    model = tiny_model().eval()

    def eos_logits(input_ids, past_key_values=None):
        logits = torch.zeros(
            (input_ids.shape[0], 1, model.config.vocab_size),
            device=input_ids.device,
        )
        logits[:, :, 17] = 100.0
        cache_shape = (
            input_ids.shape[0],
            model.config.n_head,
            input_ids.shape[1],
            model.config.n_embd // model.config.n_head,
        )
        key = torch.zeros(cache_shape, device=input_ids.device)
        return logits, ((key, torch.zeros_like(key)),)

    monkeypatch.setattr(model, "forward_cached", eos_logits)
    generated = model.generate(
        torch.tensor([[1, 2]]),
        max_new_tokens=10,
        temperature=0,
        eos_token_id=17,
    )
    assert generated.tolist() == [[1, 2, 17]]


def test_generation_top_k_keeps_exactly_k_tokens_when_logits_tie(monkeypatch):
    model = tiny_model().eval()
    observed_support = []

    def tied_logits(input_ids, past_key_values=None):
        logits = torch.zeros(
            (input_ids.shape[0], 1, model.config.vocab_size),
            device=input_ids.device,
        )
        cache_shape = (
            input_ids.shape[0],
            model.config.n_head,
            input_ids.shape[1],
            model.config.n_embd // model.config.n_head,
        )
        key = torch.zeros(cache_shape, device=input_ids.device)
        return logits, ((key, torch.zeros_like(key)),)

    def capture_multinomial(probabilities, num_samples):
        observed_support.extend(
            (probabilities > 0).sum(dim=-1).tolist()
        )
        return probabilities.argmax(dim=-1, keepdim=True)

    monkeypatch.setattr(model, "forward_cached", tied_logits)
    monkeypatch.setattr(torch, "multinomial", capture_multinomial)
    model.generate(
        torch.tensor([[1, 2]]),
        max_new_tokens=1,
        temperature=1.0,
        top_k=2,
    )
    assert observed_support == [2]


def test_generation_rejects_top_k_above_vocabulary_size():
    model = tiny_model().eval()
    with pytest.raises(ValueError, match="cannot exceed"):
        model.generate(torch.tensor([[1, 2]]), max_new_tokens=1, top_k=301)


def test_attention_and_mlp_residual_projections_share_scaled_initialization(
    preserve_global_rng_state,
):
    torch.manual_seed(45)
    config = GPTConfig(
        vocab_size=512,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=128,
        dropout=0.0,
    )
    model = GPT(config)
    expected_std = 0.02 / (2 * config.n_layer) ** 0.5

    for block in model.transformer["h"]:
        attention_std = block.attn.c_proj.weight.std(unbiased=False).item()
        mlp_std = block.ffn.net[2].weight.std(unbiased=False).item()
        assert abs(attention_std - expected_std) < expected_std * 0.05
        assert abs(mlp_std - expected_std) < expected_std * 0.05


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



@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"vocab_size": 0}, "vocab_size"),
        ({"block_size": 0}, "block_size"),
        ({"n_layer": 0}, "n_layer"),
        ({"n_head": 0}, "n_head"),
        ({"n_embd": 0}, "n_embd"),
        ({"n_embd": 7}, "divisible"),
        ({"dropout": float("nan")}, "dropout"),
        ({"dropout": float("inf")}, "dropout"),
        ({"dropout": 1.0}, "dropout"),
        ({"dropout": -0.1}, "dropout"),
        ({"bias": 1}, "bias"),
    ],
)
def test_gpt_config_rejects_invalid_architecture_values(overrides, message):
    values = {
        "vocab_size": 300,
        "block_size": 16,
        "n_layer": 1,
        "n_head": 2,
        "n_embd": 8,
        "dropout": 0.0,
        "bias": True,
    }
    values.update(overrides)
    with pytest.raises(ValueError, match=message):
        GPTConfig(**values)


@pytest.mark.parametrize(
    ("tokens", "error_type", "message"),
    [
        (torch.ones(8, dtype=torch.long), ValueError, "shape"),
        (torch.ones((1, 0), dtype=torch.long), ValueError, "at least one token"),
        (torch.ones((1, 17), dtype=torch.long), ValueError, "exceeds block_size"),
        (torch.ones((1, 8), dtype=torch.float32), TypeError, "integer dtype"),
        (torch.empty((0, 8), dtype=torch.long), ValueError, "batch item"),
    ],
)
def test_forward_rejects_malformed_input_tensors(tokens, error_type, message):
    model = tiny_model().eval()
    with pytest.raises(error_type, match=message):
        model(tokens)


def test_forward_rejects_non_long_targets_before_running_the_model():
    model = tiny_model()
    tokens = torch.randint(0, 300, (2, 8))
    targets = torch.randint(0, 300, (2, 8), dtype=torch.int32)

    with pytest.raises(TypeError, match="torch.long"):
        model(tokens, targets=targets)


def test_forward_supports_non_contiguous_input_and_target_tensors():
    model = tiny_model()
    tokens = torch.randint(0, 300, (2, 16))[:, ::2]
    targets = torch.randint(0, 300, (2, 16))[:, ::2]

    assert not tokens.is_contiguous()
    assert not targets.is_contiguous()
    logits, loss = model(tokens, targets=targets)

    assert logits.shape == (2, 8, 300)
    assert loss is not None and torch.isfinite(loss)

def test_cached_forward_matches_full_sequence_logits():
    torch.manual_seed(29)
    model = tiny_model().eval()
    tokens = torch.randint(0, model.config.vocab_size, (2, 11))
    full_logits, _ = model(tokens, targets=tokens)

    cached_logits, cache = model.forward_cached(tokens[:, :4])
    assert torch.allclose(
        cached_logits,
        full_logits[:, 3:4, :],
        atol=1e-6,
        rtol=1e-5,
    )
    assert len(cache) == model.config.n_layer
    assert all(
        key.shape == value.shape == (2, 2, 4, 4)
        for key, value in cache
    )

    for position in range(4, tokens.shape[1]):
        cached_logits, cache = model.forward_cached(
            tokens[:, position:position + 1],
            cache,
        )
        assert torch.allclose(
            cached_logits,
            full_logits[:, position:position + 1, :],
            atol=1e-6,
            rtol=1e-5,
        ), f"cached logits diverged at position {position}"
        assert all(
            key.shape[-2] == value.shape[-2] == position + 1
            for key, value in cache
        )


@pytest.mark.parametrize(
    ("cache_factory", "message"),
    [
        (lambda _model: (), "one key/value pair per transformer layer"),
        (
            lambda _model: ((torch.zeros(1, 2, 1, 4),),),
            "must contain key and value tensors",
        ),
        (
            lambda _model: (
                (torch.zeros(1, 2, 1, 3), torch.zeros(1, 2, 1, 3)),
            ),
            "dimensions or device",
        ),
    ],
)
def test_cached_forward_rejects_malformed_key_value_state(cache_factory, message):
    model = tiny_model().eval()
    tokens = torch.tensor([[1]], dtype=torch.long)
    malformed_cache = cache_factory(model)
    with pytest.raises(ValueError, match=message):
        model.forward_cached(tokens, malformed_cache)


def test_cached_forward_rejects_context_overflow():
    model = tiny_model().eval()
    tokens = torch.randint(0, model.config.vocab_size, (1, model.config.block_size))
    _logits, cache = model.forward_cached(tokens)
    with pytest.raises(ValueError, match="exceeds block_size"):
        model.forward_cached(torch.tensor([[1]]), cache)


def test_cached_forward_requires_evaluation_mode():
    model = tiny_model().train()
    with pytest.raises(ValueError, match="evaluation mode"):
        model.forward_cached(torch.tensor([[1]], dtype=torch.long))

def test_gpt_generate_uses_cached_prefill_and_single_token_decode(monkeypatch):
    model = tiny_model().eval()
    prompt = torch.tensor([[1, 2, 3]])
    original_forward_cached = model.forward_cached
    cached_input_lengths = []

    def track_cache(input_ids, past_key_values=None):
        cached_input_lengths.append(input_ids.shape[1])
        return original_forward_cached(input_ids, past_key_values)

    monkeypatch.setattr(model, "forward_cached", track_cache)
    generated = model.generate(
        prompt,
        max_new_tokens=4,
        temperature=0,
        top_k=0,
    )

    assert generated.shape == (1, 7)
    assert cached_input_lengths == [3, 1, 1, 1]


def test_gpt_generate_rebuilds_cache_when_context_window_slides(monkeypatch):
    model = tiny_model().eval()
    prompt = torch.randint(
        0,
        model.config.vocab_size,
        (1, model.config.block_size - 1),
    )
    original_forward_cached = model.forward_cached
    cached_input_lengths = []

    def track_cache(input_ids, past_key_values=None):
        cached_input_lengths.append(input_ids.shape[1])
        return original_forward_cached(input_ids, past_key_values)

    monkeypatch.setattr(model, "forward_cached", track_cache)
    generated = model.generate(
        prompt,
        max_new_tokens=3,
        temperature=0,
        top_k=0,
    )

    assert generated.shape[1] == prompt.shape[1] + 3
    assert cached_input_lengths == [
        model.config.block_size - 1,
        1,
        model.config.block_size,
    ]


def test_gpt_generate_uses_kv_cache_in_eval_mode(monkeypatch):
    model = tiny_model().eval()
    calls = []
    original_forward_cached = model.forward_cached

    def track_forward_cached(input_ids, past_key_values=None):
        calls.append(input_ids.shape[1])
        return original_forward_cached(input_ids, past_key_values)

    forward_calls = []
    original_forward = model.forward

    def track_forward(input_ids, targets=None, **kwargs):
        forward_calls.append(input_ids.shape[1])
        return original_forward(input_ids, targets, **kwargs)

    monkeypatch.setattr(model, "forward_cached", track_forward_cached)
    monkeypatch.setattr(model, "forward", track_forward)
    prompt = torch.tensor([[1, 2, 3]])
    generated = model.generate(
        prompt,
        max_new_tokens=3,
        temperature=0,
        top_k=0,
    )

    assert generated.shape == (1, 6)
    assert calls == [3, 1, 1]
    assert forward_calls == [3, 1, 1]


def test_single_batch_overfit_confirms_gradient_flow_and_optimizer_updates(
    preserve_global_rng_state,
):
    """A small GPT must learn a fixed batch before large training is trusted."""
    torch.manual_seed(42)
    config = GPTConfig(
        vocab_size=64,
        block_size=32,
        n_layer=2,
        n_head=4,
        n_embd=32,
        dropout=0.0,
    )
    model = GPT(config)
    model.train()

    inputs = torch.randint(0, config.vocab_size, (4, 16))
    targets = torch.roll(inputs, shifts=-1, dims=1)
    optimizer = model.configure_optimizer(
        learning_rate=1e-2,
        weight_decay=0.0,
    )

    with torch.no_grad():
        _, initial_loss = model(inputs, targets=targets)
    assert initial_loss is not None and torch.isfinite(initial_loss)

    for _ in range(400):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(inputs, targets=targets)
        assert loss is not None and torch.isfinite(loss)

        loss.backward()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        assert gradients
        assert all(torch.isfinite(gradient).all() for gradient in gradients)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
            error_if_nonfinite=True,
        )
        optimizer.step()

    with torch.no_grad():
        _, final_loss = model(inputs, targets=targets)

    assert final_loss is not None and torch.isfinite(final_loss)
    assert final_loss.item() < initial_loss.item() * 0.1
    assert model.transformer["wte"].weight is model.lm_head.weight

