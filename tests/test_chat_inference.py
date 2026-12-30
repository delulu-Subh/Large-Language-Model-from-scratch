from types import SimpleNamespace

import torch
from torch import nn

from chat import _apply_top_p, _trim_history, generate_reply
from chat_format import END_TURN_TOKEN


class ByteTokenizer:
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
        assert "latest user message exceed" in str(exc)
    else:
        raise AssertionError("Expected oversized prompt to raise ValueError")
