import json

import torch

from api.runtime import MiniGPTRuntime
from model import GPT, GPTConfig
from tokenizer import BPETokenizer


def test_runtime_loads_project_checkpoint_and_streams_local_tokens(tmp_path, preserve_global_rng_state):
    corpus = (
        "the quick brown fox jumps over the lazy dog. "
        "MiniGPT learns from byte pair encoding. "
    ) * 40
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    config = GPTConfig(
        vocab_size=len(tokenizer),
        block_size=256,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    torch.manual_seed(7)
    model = GPT(config)
    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save({
        "step": 12,
        "val_loss": 4.2,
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
    }, checkpoint_path)

    runtime = MiniGPTRuntime(
        checkpoint_path,
        tokenizer_path,
        device="cpu",
    )
    info = runtime.model_info()
    assert "model" not in runtime.checkpoint
    assert "optimizer" not in runtime.checkpoint
    assert "rng_state" not in runtime.checkpoint
    assert info["name"] == "MiniGPT"
    assert info["status"] == "ready"
    assert info["external_llm"] is False
    assert info["tokenizer_fingerprint_verified"] is False
    assert info["instruction_tuned"] is False
    assert info["training_method"] == "pretraining"
    assert info["checkpoint_step"] == 12
    assert info["vocabulary_size"] == len(tokenizer)

    chunks = list(runtime.stream_reply(
        [
            {"role": "system", "content": "You are a small test assistant."},
            {"role": "user", "content": "Hello."},
        ],
        max_new_tokens=4,
        temperature=1.0,
        top_k=1,
        top_p=1.0,
    ))
    assert all(isinstance(chunk, str) for chunk in chunks)
    assert sum(len(chunk) for chunk in chunks) <= 20


def test_runtime_identifies_assistant_only_sft_checkpoint(tmp_path):
    corpus = ("MiniGPT instruction tuning metadata check. " * 30)
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    config = GPTConfig(
        vocab_size=len(tokenizer),
        block_size=128,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config)
    checkpoint_path = tmp_path / "sft.pt"
    torch.save({
        "step": 4,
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
        "training": {"method": "assistant_only_sft"},
    }, checkpoint_path)

    runtime = MiniGPTRuntime(
        checkpoint_path,
        tokenizer_path,
        device="cpu",
    )
    info = runtime.model_info()
    assert info["instruction_tuned"] is True
    assert info["training_method"] == "assistant_only_sft"
