from types import SimpleNamespace

import pytest
import torch
from torch import nn

from generate import (
    generate_streaming,
    generate_text,
    load_model_and_tokenizer,
)
from checkpoint_utils import sha256_file
from model import GPT, GPTConfig
from tokenizer import BPETokenizer


class ByteTokenizer:
    def __init__(self):
        self.vocab = {index: bytes([index]) for index in range(256)}

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, token_ids):
        return bytes(token_ids).decode("utf-8", errors="replace")


class ScriptedModel(nn.Module):
    def __init__(self, output):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(block_size=128)
        self.output_ids = list(output.encode("utf-8"))
        self.index = 0
        self.eval()

    def forward(self, input_ids):
        token = self.output_ids[self.index]
        self.index += 1
        logits = torch.full(
            (input_ids.shape[0], 1, 256),
            -1000.0,
            device=input_ids.device,
        )
        logits[:, :, token] = 1000.0
        return logits, None


def test_streaming_generation_preserves_multibyte_utf8(capsys):
    generated_text = "नमस्ते — 東京 🙂"
    model = ScriptedModel(generated_text)
    tokenizer = ByteTokenizer()

    generate_streaming(
        model,
        tokenizer,
        prompt="Prompt: ",
        max_tokens=len(model.output_ids),
        temperature=1.0,
        top_k=1,
    )

    assert capsys.readouterr().out == "Prompt: " + generated_text + "\n"


def test_generation_loader_verifies_checkpoint_tokenizer_pair(tmp_path):
    tokenizer = BPETokenizer()
    tokenizer.train("MiniGPT generation loader pairing test " * 30, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    config = GPTConfig(
        vocab_size=len(tokenizer),
        block_size=64,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config)
    checkpoint_path = tmp_path / "paired.pt"
    torch.save({
        "step": 1,
        "model": model.state_dict(),
        "config": {
            "vocab_size": config.vocab_size,
            "block_size": config.block_size,
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "dropout": config.dropout,
            "bias": config.bias,
        },
        "tokenizer_sha256": sha256_file(tokenizer_path),
    }, checkpoint_path)

    loaded_model, loaded_tokenizer, verified = load_model_and_tokenizer(
        str(checkpoint_path), str(tokenizer_path), "cpu"
    )
    assert loaded_model.config.vocab_size == len(loaded_tokenizer)
    assert verified is True

    other_tokenizer = BPETokenizer()
    other_tokenizer.train("a different tokenizer training corpus " * 30, vocab_size=300)
    other_tokenizer.save(str(tokenizer_path))
    with pytest.raises(ValueError, match="fingerprint does not match"):
        load_model_and_tokenizer(str(checkpoint_path), str(tokenizer_path), "cpu")


@pytest.mark.parametrize("generator", [generate_text, generate_streaming])
@pytest.mark.parametrize("temperature", [float("nan"), float("inf"), float("-inf")])
def test_generation_wrappers_reject_non_finite_temperature(generator, temperature):
    model = ScriptedModel("x")
    tokenizer = ByteTokenizer()

    with pytest.raises(
        ValueError, match="temperature must be finite and non-negative"
    ):
        generator(
            model,
            tokenizer,
            prompt="Prompt: ",
            max_tokens=1,
            temperature=temperature,
            top_k=1,
        )



def test_streaming_generation_rejects_training_mode(capsys):
    model = ScriptedModel("G").train()
    tokenizer = ByteTokenizer()
    with pytest.raises(RuntimeError, match=r"model\.eval\(\)"):
        generate_streaming(
            model, tokenizer, prompt="Prompt: ", max_tokens=1,
            temperature=0, top_k=0,
        )


def test_streaming_generation_temperature_zero_uses_greedy_argmax(capsys):
    model = ScriptedModel("G")
    tokenizer = ByteTokenizer()

    generate_streaming(
        model,
        tokenizer,
        prompt="Prompt: ",
        max_tokens=1,
        temperature=0,
        top_k=0,
    )

    assert capsys.readouterr().out == "Prompt: G\n"


def test_streaming_generation_allows_zero_top_k_and_rejects_negative_top_k():
    import pytest

    model = ScriptedModel("G")
    tokenizer = ByteTokenizer()
    with pytest.raises(ValueError, match="top_k must be zero"):
        generate_streaming(
            model,
            tokenizer,
            prompt="Prompt: ",
            max_tokens=1,
            temperature=1.0,
            top_k=-1,
        )
