"""Inspect MiniGPT checkpoint metadata and the local training hardware."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path

import torch

from checkpoint_utils import load_model_checkpoint
from tokenizer import BPETokenizer


def hardware_report() -> dict[str, object]:
    report: dict[str, object] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cpu_logical_cores": os.cpu_count(),
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(
            hasattr(torch.backends, "mps") and torch.backends.mps.is_available()
        ),
    }

    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        report["cuda_device"] = properties.name
        report["cuda_total_memory_gib"] = round(
            properties.total_memory / (1024 ** 3), 2
        )
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info(0)
            report["cuda_free_memory_gib"] = round(free_bytes / (1024 ** 3), 2)
            report["cuda_runtime_memory_gib"] = round(total_bytes / (1024 ** 3), 2)
        except (AttributeError, RuntimeError):
            pass

    return report


def inspect(checkpoint_path: str, tokenizer_path: str) -> dict[str, object]:
    checkpoint_file = Path(checkpoint_path)
    tokenizer_file = Path(tokenizer_path)
    if not checkpoint_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_file}")
    if not tokenizer_file.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_file}")

    # Load on CPU so inspection does not consume or require GPU memory.
    model, checkpoint = load_model_checkpoint(checkpoint_file, "cpu")
    tokenizer = BPETokenizer.load(str(tokenizer_file))
    config = model.config

    result: dict[str, object] = {
        "checkpoint": str(checkpoint_file.resolve()),
        "checkpoint_size_bytes": checkpoint_file.stat().st_size,
        "tokenizer": str(tokenizer_file.resolve()),
        "tokenizer_size_bytes": tokenizer_file.stat().st_size,
        "tokenizer_vocab_size": len(tokenizer),
        "model_vocab_size": config.vocab_size,
        "tokenizer_matches_model": len(tokenizer) == config.vocab_size,
        "architecture": {
            "layers": config.n_layer,
            "attention_heads": config.n_head,
            "embedding_dimension": config.n_embd,
            "context_length": config.block_size,
            "dropout": config.dropout,
            "bias": config.bias,
        },
        "parameters": model.num_parameters(),
        "state_dict_tensor_bytes": sum(
            tensor.numel() * tensor.element_size()
            for tensor in model.state_dict().values()
        ),
        "parameter_dtype": str(next(model.parameters()).dtype),
        "training_step": checkpoint.get("step"),
        "validation_loss": checkpoint.get("val_loss"),
        "hardware": hardware_report(),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect a MiniGPT checkpoint and local hardware"
    )
    parser.add_argument("--checkpoint", default="checkpoint_50mb.pt")
    parser.add_argument("--tokenizer", default="tokenizer.json")
    args = parser.parse_args()

    report = inspect(args.checkpoint, args.tokenizer)
    print(json.dumps(report, indent=2))
    if not report["tokenizer_matches_model"]:
        raise SystemExit(
            "ERROR: tokenizer vocabulary does not match model vocabulary. "
            "Use the tokenizer associated with this checkpoint."
        )


if __name__ == "__main__":
    main()
