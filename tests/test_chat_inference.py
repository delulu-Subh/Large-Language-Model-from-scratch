from types import SimpleNamespace

import torch
import pytest
from torch import nn

from chat import _apply_top_p, _trim_history, generate_reply, iter_reply_chunks
from chat_format import END_TURN_TOKEN


class ByteTokenizer:
    def __init__(self):
        self.vocab = {index: bytes([index]) for index in range(256)}

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, token_ids: list[int]) -> str:
        return bytes(token_ids).decode("utf-8")


class ScriptedModel(nn.Module):
    """Deterministic test double that emits a fixed byte sequence."""

    def __init__(self, output: str):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(block_size=256)
        self.script = list(output.encode("utf-8"))
        self.calls = 0

    def forward(self, input_ids):
        token_id = self.script[self.calls] if self.calls < len(self.script) else 0
        self.calls += 1
        logits = torch.full(
            (input_ids.shape[0], 1, 256),
            -1000.0,
            device=input_ids.device,
        )
        logits[:, :, token_id] = 1000.0
        return logits, None


def test_generate_reply_stops_at_end_of_turn_token():
    tokenizer = ByteTokenizer()
    model = ScriptedModel("OK" + END_TURN_TOKEN)
    reply = generate_reply(
        model,
        tokenizer,
        [{"role": "user", "content": "Say OK"}],
        max_new_tokens=64,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
    )
    assert reply == "OK"
    assert model.calls == len(("OK" + END_TURN_TOKEN).encode("utf-8"))


def test_chat_generation_stops_on_reserved_eos_token():
    class EosTokenizer(ByteTokenizer):
        eos_token_id = 256

    class EosModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))
            self.config = SimpleNamespace(block_size=256)
            self.script = list("OK".encode("utf-8")) + [256]
            self.calls = 0

        def forward(self, input_ids):
            token_id = self.script[self.calls]
            self.calls += 1
            logits = torch.full(
                (input_ids.shape[0], 1, 257),
                -1000.0,
                device=input_ids.device,
            )
            logits[:, :, token_id] = 1000.0
            return logits, None

    tokenizer = EosTokenizer()
    model = EosModel()
    chunks = list(iter_reply_chunks(
        model,
        tokenizer,
        [{"role": "user", "content": "Say OK"}],
        max_new_tokens=10,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
    ))
    assert "".join(chunks) == "OK"
    assert model.calls == 3
    assert model.training is True  # generation restores the caller's mode


def test_chat_top_k_keeps_exactly_k_tokens_when_logits_tie(monkeypatch):
    class TiedSamplingModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))
            self.config = SimpleNamespace(block_size=128)

        def forward(self, input_ids):
            logits = torch.zeros(
                (input_ids.shape[0], 1, 256),
                device=input_ids.device,
            )
            logits[:, :, ord("A")] = 2.0
            logits[:, :, ord("B")] = 2.0
            return logits, None

    observed_support = []

    def capture_multinomial(probabilities, num_samples):
        observed_support.extend((probabilities > 0).sum(dim=-1).tolist())
        return probabilities.argmax(dim=-1, keepdim=True)

    monkeypatch.setattr(torch, "multinomial", capture_multinomial)
    model = TiedSamplingModel()
    chunks = list(iter_reply_chunks(
        model,
        ByteTokenizer(),
        [{"role": "user", "content": "Choose a token"}],
        max_new_tokens=1,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
    ))
    assert len("".join(chunks)) == 1
    assert observed_support == [1]
    assert model.training is True


def test_chat_sampling_rejects_top_k_above_model_vocabulary():
    model = ScriptedModel("x")
    with pytest.raises(ValueError, match="cannot exceed"):
        list(iter_reply_chunks(
            model,
            ByteTokenizer(),
            [{"role": "user", "content": "Try a token"}],
            max_new_tokens=1,
            temperature=1.0,
            top_k=257,
            top_p=1.0,
        ))


def test_top_p_keeps_minimum_prefix_covering_probability():
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]])
    filtered = _apply_top_p(logits, 0.7)
    assert torch.isfinite(filtered).sum().item() == 2
    assert torch.isneginf(filtered[0, 2:]).all()


def test_top_p_rejects_invalid_threshold():
    try:
        _apply_top_p(torch.zeros((1, 4)), 0.0)
    except ValueError as exc:
        assert "top_p" in str(exc)
    else:
        raise AssertionError("Expected invalid top_p to raise ValueError")


def test_history_trimming_preserves_system_prompt_and_latest_user_turn():
    tokenizer = ByteTokenizer()
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "A" * 35},
        {"role": "assistant", "content": "B" * 35},
        {"role": "user", "content": "latest question"},
    ]
    trimmed = _trim_history(messages, tokenizer, block_size=100, max_new_tokens=20)
    assert trimmed[0] == messages[0]
    assert trimmed[-1] == messages[-1]
    assert len(trimmed) < len(messages)


def test_history_trimming_rejects_single_oversized_user_prompt():
    tokenizer = ByteTokenizer()
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "question " * 100},
    ]
    try:
        _trim_history(messages, tokenizer, block_size=64, max_new_tokens=16)
    except ValueError as exc:
        assert "latest user message leave no room" in str(exc)
    else:
        raise AssertionError("Expected oversized prompt to raise ValueError")



def test_incremental_stream_suppresses_stop_marker_and_preserves_unicode():
    tokenizer = ByteTokenizer()
    expected = "MiniGPT says: नमस्ते — 東京 🙂"
    model = ScriptedModel(expected + END_TURN_TOKEN)
    chunks = list(iter_reply_chunks(
        model,
        tokenizer,
        [{"role": "user", "content": "Say hello in multiple languages."}],
        max_new_tokens=128,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
    ))
    assert "".join(chunks) == expected
    assert END_TURN_TOKEN not in "".join(chunks)


def test_incremental_stream_suppresses_partial_stop_prefix_at_token_limit():
    tokenizer = ByteTokenizer()
    partial = "answer<|end"
    model = ScriptedModel(partial)
    chunks = list(iter_reply_chunks(
        model,
        tokenizer,
        [{"role": "user", "content": "Answer briefly."}],
        max_new_tokens=len(partial.encode("utf-8")),
        temperature=1.0,
        top_k=1,
        top_p=1.0,
    ))
    assert "".join(chunks) == "answer"
    assert "<|" not in "".join(chunks)


def test_streaming_runs_model_forward_with_gradients_disabled():
    tokenizer = ByteTokenizer()

    class GradCheckingModel(ScriptedModel):
        def __init__(self, output):
            super().__init__(output)
            self.grad_enabled_during_forward = []

        def forward(self, input_ids):
            self.grad_enabled_during_forward.append(torch.is_grad_enabled())
            return super().forward(input_ids)

    model = GradCheckingModel("safe")
    list(iter_reply_chunks(
        model,
        tokenizer,
        [{"role": "user", "content": "Test inference mode."}],
        max_new_tokens=4,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
    ))
    assert model.grad_enabled_during_forward
    assert all(enabled is False for enabled in model.grad_enabled_during_forward)


def test_history_trimming_reserves_the_requested_generation_budget():
    tokenizer = ByteTokenizer()
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "old question " * 30},
        {"role": "assistant", "content": "old answer " * 30},
        {"role": "user", "content": "latest question"},
    ]
    trimmed = _trim_history(
        messages,
        tokenizer,
        block_size=512,
        max_new_tokens=384,
    )
    from chat_format import encode_prompt
    assert len(encode_prompt(tokenizer, trimmed)) <= 128
    assert trimmed[0] == messages[0]
    assert trimmed[-1] == messages[-1]



def test_greedy_decoding_uses_argmax_on_tied_logits():
    class TiedModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
            self.config = SimpleNamespace(block_size=128)

        def forward(self, input_ids):
            logits = torch.zeros(
                (input_ids.shape[0], 1, 256),
                device=input_ids.device,
            )
            logits[:, :, ord("B")] = 2.0
            logits[:, :, ord("A")] = 2.0
            return logits, None

    tokenizer = ByteTokenizer()
    model = TiedModel()
    first = generate_reply(
        model,
        tokenizer,
        [{"role": "user", "content": "Pick the maximum."}],
        max_new_tokens=1,
        temperature=1.0,
        greedy=True,
    )
    second = generate_reply(
        model,
        tokenizer,
        [{"role": "user", "content": "Pick the maximum."}],
        max_new_tokens=1,
        temperature=1.0,
        greedy=True,
    )
    assert first == second == "A"


def test_history_trimming_reduces_response_budget_for_long_latest_prompt():
    tokenizer = ByteTokenizer()
    messages = [
        {"role": "system", "content": "S" * 10},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "latest " * 20},
    ]
    block_size = 512
    trimmed = _trim_history(
        messages,
        tokenizer,
        block_size=block_size,
        max_new_tokens=400,
    )
    from chat_format import encode_prompt
    minimum_prompt = encode_prompt(
        tokenizer,
        [messages[0], messages[-1]],
    )
    trimmed_prompt = encode_prompt(tokenizer, trimmed)

    assert trimmed[0] == messages[0]
    assert trimmed[-1] == messages[-1]
    assert len(trimmed_prompt) <= block_size - 1
    assert len(trimmed_prompt) == len(minimum_prompt)


def test_history_trimming_rejects_prompt_that_fills_context_window():
    tokenizer = ByteTokenizer()
    messages = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "x" * 200},
    ]
    with pytest.raises(ValueError, match="leave no room for generation"):
        _trim_history(messages, tokenizer, block_size=64, max_new_tokens=32)


def test_sampling_rejects_non_finite_temperature():
    tokenizer = ByteTokenizer()
    model = ScriptedModel("test")
    for temperature in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="temperature must be finite"):
            list(iter_reply_chunks(
                model,
                tokenizer,
                [{"role": "user", "content": "Hello"}],
                temperature=temperature,
                max_new_tokens=2,
            ))

def test_chat_uses_kv_cache_for_single_token_decode_steps():
    tokenizer = ByteTokenizer()
    model = ScriptedModel("hello")
    cache_input_lengths = []

    def forward_cached(input_ids, past_key_values=None):
        cache_input_lengths.append(input_ids.shape[1])
        logits, _ = model(input_ids)
        return logits, {"decode_step": len(cache_input_lengths)}

    model.forward_cached = forward_cached
    chunks = list(iter_reply_chunks(
        model,
        tokenizer,
        [{"role": "user", "content": "Return hello."}],
        max_new_tokens=5,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
        greedy=True,
    ))

    assert "".join(chunks) == "hello"
    assert model.calls == 5
    assert cache_input_lengths[0] > 1
    assert cache_input_lengths[1:] == [1, 1, 1, 1]

