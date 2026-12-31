import torch

from checkpoint_utils import (
    load_model_checkpoint,
    read_checkpoint,
    resolve_config,
    sha256_file,
    validate_tokenizer_checkpoint,
)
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


def test_loads_legacy_checkpoint_with_persisted_causal_masks(tmp_path):
    config = GPTConfig(
        vocab_size=256, block_size=32, n_layer=2, n_head=2, n_embd=8, dropout=0.0
    )
    original = GPT(config)
    legacy_state = dict(original.state_dict())
    for layer_index, block in enumerate(original.transformer["h"]):
        legacy_state[f"transformer.h.{layer_index}.attn.mask"] = (
            block.attn.mask.float().clone()
        )

    path = tmp_path / "legacy-with-masks.pt"
    torch.save({
        "model": legacy_state,
        "config": {
            "vocab_size": config.vocab_size,
            "block_size": config.block_size,
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "dropout": config.dropout,
            "bias": config.bias,
        },
        "step": 11,
    }, path)

    loaded, metadata = load_model_checkpoint(path, "cpu")
    assert metadata["step"] == 11
    assert not any(key.endswith(".attn.mask") for key in loaded.state_dict())
    for name, tensor in original.state_dict().items():
        assert torch.equal(tensor, loaded.state_dict()[name])


def test_rejects_corrupted_legacy_attention_mask(tmp_path):
    import pytest

    config = GPTConfig(
        vocab_size=256, block_size=32, n_layer=1, n_head=1, n_embd=8, dropout=0.0
    )
    model = GPT(config)
    legacy_state = dict(model.state_dict())
    mask_key = "transformer.h.0.attn.mask"
    legacy_mask = model.transformer["h"][0].attn.mask.float().clone()
    legacy_mask[0, 0, 0, -1] = 1.0
    legacy_state[mask_key] = legacy_mask
    path = tmp_path / "corrupted-mask.pt"
    torch.save({
        "model": legacy_state,
        "config": {
            "vocab_size": config.vocab_size,
            "block_size": config.block_size,
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "dropout": config.dropout,
            "bias": config.bias,
        },
    }, path)

    with pytest.raises(ValueError, match="does not match the model context"):
        load_model_checkpoint(path, "cpu")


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


def test_tokenizer_fingerprint_accepts_matching_bytes_and_rejects_mismatch(tmp_path):
    import pytest

    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text('{"vocab": "paired"}', encoding="utf-8")
    checkpoint = {"tokenizer_sha256": sha256_file(tokenizer_path)}

    assert validate_tokenizer_checkpoint(tokenizer_path, checkpoint) is True

    tokenizer_path.write_text('{"vocab": "different"}', encoding="utf-8")
    with pytest.raises(ValueError, match="does not match this checkpoint"):
        validate_tokenizer_checkpoint(tokenizer_path, checkpoint)


def test_legacy_checkpoint_without_tokenizer_fingerprint_is_unverified(tmp_path):
    tokenizer_path = tmp_path / "legacy-tokenizer.json"
    tokenizer_path.write_text('{"vocab": "legacy"}', encoding="utf-8")
    assert validate_tokenizer_checkpoint(tokenizer_path, {"step": 10}) is False



def test_resolve_revalidates_legacy_config_objects():
    import pytest

    config = GPTConfig(
        vocab_size=300,
        block_size=32,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    # Pickle-restored dataclass objects do not run __post_init__, and mutable
    # legacy instances can also contain invalid values.
    config.n_head = 0

    with pytest.raises(ValueError, match="Invalid GPT configuration.*n_head"):
        resolve_config(config)



def test_rejects_checkpoint_with_non_mapping_model_payload(tmp_path):
    import pytest

    path = tmp_path / "invalid-model-payload.pt"
    torch.save({
        "model": ["not", "a", "state", "dictionary"],
        "config": {
            "vocab_size": 256,
            "block_size": 32,
            "n_layer": 1,
            "n_head": 1,
            "n_embd": 8,
            "dropout": 0.0,
            "bias": True,
        },
    }, path)

    with pytest.raises(ValueError, match="state-dictionary mapping"):
        load_model_checkpoint(path, "cpu")


def test_model_state_shape_validation_prevents_partial_weight_updates():
    import pytest

    from checkpoint_utils import load_model_state_dict

    model = GPT(GPTConfig(
        vocab_size=256,
        block_size=32,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
    ))
    original = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
    corrupted = dict(model.state_dict())
    first_key = next(iter(corrupted))
    last_key = next(reversed(corrupted))
    corrupted[first_key] = torch.zeros_like(corrupted[first_key])
    corrupted[last_key] = torch.empty((0,), dtype=corrupted[last_key].dtype)

    with pytest.raises(RuntimeError, match="size mismatch"):
        load_model_state_dict(model, corrupted)

    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, original[name])


def test_model_state_validation_rejects_non_finite_weights_without_partial_updates():
    import pytest

    from checkpoint_utils import load_model_state_dict

    model = GPT(GPTConfig(
        vocab_size=256,
        block_size=32,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
    ))
    original = {
        name: tensor.detach().clone()
        for name, tensor in model.state_dict().items()
    }
    corrupted = dict(model.state_dict())
    floating_key = next(
        name for name, tensor in corrupted.items() if tensor.is_floating_point()
    )
    corrupted[floating_key] = corrupted[floating_key].clone()
    corrupted[floating_key].view(-1)[0] = float("nan")

    with pytest.raises(ValueError, match="contains non-finite values"):
        load_model_state_dict(model, corrupted)

    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, original[name])


def test_load_model_state_dict_rejects_non_mapping_input():
    import pytest

    model = GPT(GPTConfig(
        vocab_size=256,
        block_size=32,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
    ))
    from checkpoint_utils import load_model_state_dict

    with pytest.raises(TypeError, match="state-dictionary mapping"):
        load_model_state_dict(model, [])

def test_model_checkpoint_metadata_excludes_large_tensor_payloads_by_default(tmp_path):
    config = GPTConfig(
        vocab_size=256,
        block_size=32,
        n_layer=1,
        n_head=1,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config)
    optimizer = model.configure_optimizer(learning_rate=1e-3)
    objective = sum(parameter.square().sum() for parameter in model.parameters())
    objective.backward()
    optimizer.step()
    assert optimizer.state
    path = tmp_path / "checkpoint-with-training-state.pt"
    torch.save({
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
        "step": 7,
        "val_loss": 1.25,
        "optimizer": optimizer.state_dict(),
        "rng_state": {
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": [],
            "torch_mps": None,
        },
        "training": {"method": "assistant_only_sft"},
    }, path)

    loaded, metadata = load_model_checkpoint(path, "cpu")
    assert loaded.config == config
    assert metadata["step"] == 7
    assert metadata["training"]["method"] == "assistant_only_sft"
    assert "model" not in metadata
    assert "optimizer" not in metadata
    assert "rng_state" not in metadata

    _resumed, resume_metadata = load_model_checkpoint(
        path, "cpu", include_training_state=True
    )
    assert "model" not in resume_metadata
    assert isinstance(resume_metadata["optimizer"], dict)
    assert resume_metadata["optimizer"]["state"]
    assert isinstance(resume_metadata["rng_state"], dict)
    assert all(
        tensor.device.type == "cpu"
        for state in resume_metadata["optimizer"]["state"].values()
        for tensor in state.values()
        if isinstance(tensor, torch.Tensor)
    )

