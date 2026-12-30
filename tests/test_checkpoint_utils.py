import torch

from checkpoint_utils import load_model_checkpoint, read_checkpoint, resolve_config
from model import GPT, GPTConfig


def test_reads_legacy_checkpoint_with_allowlisted_config(tmp_path):
    config = GPTConfig(
        vocab_size=256,
        block_size=32,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config)
    path = tmp_path / "legacy.pt"
    torch.save({"model": model.state_dict(), "config": config, "step": 4}, path)

    checkpoint = read_checkpoint(path, "cpu")
    assert isinstance(checkpoint["config"], GPTConfig)
    assert checkpoint["config"].block_size == 32


def test_loads_legacy_checkpoint_end_to_end(tmp_path):
    config = GPTConfig(
        vocab_size=256,
        block_size=32,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
    )
    original = GPT(config)
    path = tmp_path / "legacy.pt"
    torch.save({"model": original.state_dict(), "config": config, "step": 9}, path)

    loaded, metadata = load_model_checkpoint(path, "cpu")
    assert loaded.config.block_size == 32
    assert metadata["step"] == 9
    assert not loaded.training
    for name, tensor in original.state_dict().items():
        assert torch.equal(tensor, loaded.state_dict()[name])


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


def test_resolves_application_config_dict():
    config = resolve_config({
        "preset": "custom",
        "model": {
            "vocab_size": 512,
            "block_size": 64,
            "n_layer": 2,
            "n_head": 2,
            "n_embd": 16,
            "dropout": 0.0,
            "bias": True,
        },
        "train": {},
    })
    assert config.block_size == 64


def test_atomic_checkpoint_save_can_be_loaded_and_leaves_no_temp_files(tmp_path):
    from checkpoint_utils import save_checkpoint_atomic

    config = GPTConfig(
        vocab_size=256,
        block_size=32,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config)
    destination = tmp_path / "nested" / "checkpoint.pt"
    save_checkpoint_atomic({
        "model": model.state_dict(),
        "config": {
            "vocab_size": 256,
            "block_size": 32,
            "n_layer": 1,
            "n_head": 1,
            "n_embd": 8,
            "dropout": 0.0,
            "bias": True,
        },
        "step": 1,
    }, destination)

    loaded, metadata = load_model_checkpoint(destination, "cpu")
    assert metadata["step"] == 1
    assert loaded.config.block_size == 32
    assert destination.is_file()
    assert list(destination.parent.glob("*.tmp")) == []
    assert list(destination.parent.glob(".*.tmp")) == []


def test_atomic_save_failure_preserves_previous_checkpoint(tmp_path, monkeypatch):
    import pytest
    import checkpoint_utils

    destination = tmp_path / "checkpoint.pt"
    original = b"known-good-checkpoint"
    destination.write_bytes(original)

    def fail_save(*args, **kwargs):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(checkpoint_utils.torch, "save", fail_save)
    with pytest.raises(OSError, match="simulated disk failure"):
        checkpoint_utils.save_checkpoint_atomic({"step": 2}, destination)

    assert destination.read_bytes() == original
    assert list(tmp_path.glob(".*.tmp")) == []


def test_reads_legacy_checkpoint_when_only_add_safe_globals_is_available(
    tmp_path, monkeypatch
):
    import torch

    config = GPTConfig(
        vocab_size=256,
        block_size=32,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
    )
    path = tmp_path / "legacy-add-safe-globals.pt"
    torch.save({
        "model": GPT(config).state_dict(),
        "config": config,
        "step": 12,
    }, path)

    monkeypatch.setattr(torch.serialization, "safe_globals", None)
    checkpoint = read_checkpoint(path, "cpu")
    assert isinstance(checkpoint["config"], GPTConfig)
    assert checkpoint["step"] == 12
