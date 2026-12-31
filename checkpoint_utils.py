"""Safe, backwards-compatible loading helpers for MiniGPT checkpoints."""

from __future__ import annotations

import hashlib
import hmac
import inspect
import os
import pickle
import uuid
from collections.abc import Mapping
from copy import copy
from pathlib import Path
from typing import Any

import torch

from model import GPT, GPTConfig


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Return a streaming SHA-256 digest for a model artifact."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_tokenizer_checkpoint(
    tokenizer_path: str | Path,
    checkpoint: dict[str, Any],
) -> bool:
    """Verify tokenizer bytes recorded by new checkpoints; accept legacy metadata."""
    expected = checkpoint.get("tokenizer_sha256")
    if expected is None:
        return False
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError("Checkpoint contains an invalid tokenizer SHA-256 fingerprint")
    actual = sha256_file(tokenizer_path)
    if not hmac.compare_digest(actual, expected.lower()):
        raise ValueError(
            "Tokenizer fingerprint does not match this checkpoint. "
            "Use the tokenizer file saved with the model."
        )
    return True


def save_checkpoint_atomic(payload: dict[str, Any], path: str | Path) -> None:
    """Write a checkpoint to a sibling temporary file, then atomically replace.

    Keeping the temporary file in the destination directory ensures os.replace
    stays on the same filesystem. Incomplete writes never replace the last
    known-good checkpoint.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()


def read_checkpoint(path: str | Path, device: str | torch.device) -> dict[str, Any]:
    """Load tensor-only checkpoints, allow-listing the legacy GPTConfig class.

    Older project checkpoints stored a GPTConfig dataclass object. New
    checkpoints store that configuration as a plain dictionary. Checkpoints
    are always loaded with PyTorch's restricted weights-only unpickler; this
    function never falls back to unrestricted pickle deserialization.
    """
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    try:
        supports_weights_only = "weights_only" in inspect.signature(
            torch.load
        ).parameters
    except (TypeError, ValueError):
        supports_weights_only = False

    if not supports_weights_only:
        raise RuntimeError(
            "This PyTorch version does not support safe weights_only checkpoint "
            "loading. Upgrade PyTorch to a current supported version."
        )

    kwargs = {"map_location": device, "weights_only": True}
    try:
        return torch.load(checkpoint_path, **kwargs)
    except pickle.UnpicklingError:
        safe_globals = getattr(torch.serialization, "safe_globals", None)
        add_safe_globals = getattr(
            torch.serialization, "add_safe_globals", None
        )
        try:
            if safe_globals is not None:
                # Prefer the scoped context manager so the allow-list is
                # automatically removed after deserialization.
                with safe_globals([GPTConfig]):
                    return torch.load(checkpoint_path, **kwargs)

            if add_safe_globals is not None:
                # Older supported PyTorch builds expose only the process-level
                # allow-list API. Add only this project's local config class;
                # never disable weights_only or invoke unrestricted pickle.
                add_safe_globals([GPTConfig])
                return torch.load(checkpoint_path, **kwargs)

            raise RuntimeError(
                "This checkpoint uses the legacy GPTConfig object, but this "
                "PyTorch build has no safe-global allow-list API. Upgrade "
                "PyTorch to 2.4 or newer, or convert the checkpoint in a "
                "trusted environment."
            )
        except Exception as exc:
            if isinstance(exc, RuntimeError) and "no safe-global allow-list API" in str(exc):
                raise
            raise RuntimeError(
                "Could not safely load this checkpoint. Verify that it was "
                "created by this project and uses the current GPT architecture."
            ) from exc


def resolve_config(raw_config: Any) -> GPTConfig:
    """Accept both legacy GPTConfig objects and new plain-dict configs."""
    if isinstance(raw_config, GPTConfig):
        # Legacy checkpoints unpickle dataclass instances without rerunning
        # __post_init__. Reconstruct through the constructor so validation also
        # applies to older serialized objects.
        try:
            raw_config = {
                name: getattr(raw_config, name)
                for name in GPTConfig.__dataclass_fields__
            }
        except AttributeError as exc:
            raise ValueError(
                f"Invalid legacy GPT configuration in checkpoint: {exc}"
            ) from exc

    if isinstance(raw_config, dict):
        if "model" in raw_config and isinstance(raw_config["model"], dict):
            raw_config = raw_config["model"]
        try:
            return GPTConfig(**raw_config)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid GPT configuration in checkpoint: {exc}") from exc
    raise TypeError(
        "Checkpoint config must be a GPTConfig object or a configuration dictionary"
    )


def load_model_state_dict(model: GPT, state_dict: dict[str, Any]) -> None:
    """Load model weights while accepting legacy serialized causal masks.

    Older checkpoints persisted one deterministic attention mask per layer.
    Current models reconstruct those buffers from block_size and omit them
    from state dictionaries. Validate any legacy copies before dropping them,
    then keep strict loading for every learned parameter.
    """
    if not isinstance(state_dict, Mapping):
        raise TypeError("Checkpoint model weights must be a state-dictionary mapping")

    # A shallow copy preserves PyTorch's private state-dict version metadata.
    compatible_state = copy(state_dict)
    for layer_index, block in enumerate(model.transformer["h"]):
        key = f"transformer.h.{layer_index}.attn.mask"
        if key not in compatible_state:
            continue
        legacy_mask = compatible_state.pop(key)
        if not isinstance(legacy_mask, torch.Tensor):
            raise ValueError(f"Legacy attention mask {key!r} is not a tensor")
        expected = block.attn.mask.detach().to(device="cpu", dtype=torch.bool)
        actual = legacy_mask.detach().to(device="cpu", dtype=torch.bool)
        if actual.shape != expected.shape or not torch.equal(actual, expected):
            raise ValueError(
                f"Legacy attention mask {key!r} does not match the model context"
            )

    expected_state = model.state_dict()
    expected_keys = set(expected_state)
    actual_keys = set(compatible_state)
    missing_keys = sorted(expected_keys - actual_keys)
    unexpected_keys = sorted(actual_keys - expected_keys)
    if missing_keys or unexpected_keys:
        details = []
        if missing_keys:
            details.append(f"missing keys: {missing_keys}")
        if unexpected_keys:
            details.append(f"unexpected keys: {unexpected_keys}")
        raise RuntimeError(
            "Checkpoint model state is incompatible (" + "; ".join(details) + ")"
        )

    # PyTorch copies state-dictionary entries as it walks the modules. Check
    # every value and shape up front so a late corrupt tensor cannot leave an
    # earlier subset of the live model overwritten.
    for key, expected_tensor in expected_state.items():
        actual_tensor = compatible_state[key]
        if not isinstance(actual_tensor, torch.Tensor):
            raise TypeError(f"Checkpoint model tensor {key!r} is not a tensor")
        if actual_tensor.shape != expected_tensor.shape:
            raise RuntimeError(
                f"size mismatch for {key!r}: checkpoint has shape "
                f"{tuple(actual_tensor.shape)}, model expects "
                f"{tuple(expected_tensor.shape)}"
            )
        if (
            (actual_tensor.is_floating_point() or actual_tensor.is_complex())
            and not bool(torch.isfinite(actual_tensor).all().item())
        ):
            raise ValueError(
                f"Checkpoint model tensor {key!r} contains non-finite values"
            )

    model.load_state_dict(compatible_state, strict=True)


def load_model_checkpoint(
    path: str | Path,
    device: str | torch.device,
    *,
    include_training_state: bool = False,
) -> tuple[GPT, dict[str, Any]]:
    """Load model weights via CPU staging and return lightweight metadata.

    The returned metadata omits the raw model state unconditionally. Optimizer
    and RNG payloads are included only for explicit training-resume callers.
    This prevents inference/evaluation runtimes from retaining a second copy of
    the checkpoint tensors after the model has been loaded.
    """
    checkpoint = read_checkpoint(path, "cpu")
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError("Checkpoint is missing its 'model' state dictionary")
    if not isinstance(checkpoint["model"], Mapping):
        raise ValueError("Checkpoint 'model' entry must be a state-dictionary mapping")

    config = resolve_config(checkpoint.get("config"))
    model = GPT(config)
    load_model_state_dict(model, checkpoint["model"])
    model.to(device)
    model.eval()

    training_payload_keys = {"optimizer", "rng_state"}
    metadata = {
        key: value
        for key, value in checkpoint.items()
        if key != "model" and (
            include_training_state or key not in training_payload_keys
        )
    }
    return model, metadata
