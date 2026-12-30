import torch

from checkpoint_utils import read_checkpoint, resolve_config
from model import GPTConfig


def test_reads_legacy_checkpoint_with_allowlisted_config(tmp_path):
    config = GPTConfig(
        vocab_size=256,
        block_size=32,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
    )
    path = tmp_path / "legacy.pt"
    torch.save({"model": {"weight": torch.ones(1)}, "config": config}, path)

    checkpoint = read_checkpoint(path, "cpu")
    assert isinstance(checkpoint["config"], GPTConfig)
    assert checkpoint["config"].block_size == 32


def test_resolves_plain_dictionary_config():
    config = resolve_config({
        "vocab_size": 512,
        "block_size": 64,
        "n_layer": 2,
        "n_head": 2,
        "n_embd": 16,
        "dropout": 0.0,
        "bias": True,
    })
    assert isinstance(config, GPTConfig)
    assert config.vocab_size == 512
