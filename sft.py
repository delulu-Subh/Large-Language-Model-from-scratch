"""Assistant-only supervised fine-tuning for the from-scratch GPT model.

Expected JSONL row:
{"messages":[{"role":"system","content":"..."},
             {"role":"user","content":"..."},
             {"role":"assistant","content":"..."}]}

The loss is computed only for assistant content and its end-of-turn marker.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any, Sequence

import torch
from torch.utils.data import Dataset

from chat_format import encode_messages


class AssistantOnlySFTDataset(Dataset):
    """Fixed-length training blocks with all non-assistant labels masked."""

    def __init__(
        self,
        examples: Sequence[dict[str, Any]],
        tokenizer: Any,
        block_size: int,
    ) -> None:
        if block_size < 2:
            raise ValueError("block_size must be at least 2")
        self.block_size = block_size
        self.blocks: list[tuple[torch.Tensor, torch.Tensor]] = []

        for example_index, example in enumerate(examples):
            if not isinstance(example, dict) or "messages" not in example:
                raise ValueError(
                    f"example {example_index} must contain a 'messages' array"
                )
            token_ids, supervised = encode_messages(tokenizer, example["messages"])
            if len(token_ids) < 2:
                continue

            # Each block predicts the next token. The target mask is shifted
            # with the token IDs so the label belongs to the predicted token.
            # Half-window overlap gives later answer chunks more preceding
            # dialogue context instead of beginning every block cold.
            stride = max(1, block_size // 2)
            for start in range(0, len(token_ids) - 1, stride):
                stop = min(start + block_size + 1, len(token_ids))
                input_ids = token_ids[start : stop - 1]
                target_ids = token_ids[start + 1 : stop]
                target_mask = supervised[start + 1 : stop]

                # Keep the preceding half-window as model context, but do not
                # count its targets again. Every assistant target therefore
                # contributes to the SFT objective exactly once.
                if start > 0:
                    overlap = block_size - stride
                    target_mask[:min(overlap, len(target_mask))] = [
                        False
                    ] * min(overlap, len(target_mask))

                if not any(target_mask):
                    continue

                labels = [
                    token if should_train else -100
                    for token, should_train in zip(target_ids, target_mask)
                ]
                padding = block_size - len(input_ids)
                if padding > 0:
                    input_ids = input_ids + [0] * padding
                    labels = labels + [-100] * padding

                self.blocks.append((
                    torch.tensor(input_ids, dtype=torch.long),
                    torch.tensor(labels, dtype=torch.long),
                ))

        if not self.blocks:
            raise ValueError(
                "No assistant training targets were found. Check that the "
                "JSONL data contains non-empty assistant messages."
            )

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.blocks[index]


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read and validate JSONL conversation records."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"SFT dataset not found: {source}")

    examples: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on {source}:{line_number}: {exc.msg}"
                ) from exc
            if not isinstance(item, dict) or not isinstance(item.get("messages"), list):
                raise ValueError(
                    f"{source}:{line_number} must be an object with a messages array"
                )
            examples.append(item)
    if len(examples) < 2:
        raise ValueError(
            "At least two conversation examples are required for a train/validation split"
        )
    return examples


def split_examples(
    examples: Sequence[dict[str, Any]], val_split: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split by conversation, not by token block, to avoid turn leakage."""
    if not 0.0 < val_split < 1.0:
        raise ValueError("val_split must be between 0 and 1")
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    val_count = max(1, round(len(shuffled) * val_split))
    val_count = min(val_count, len(shuffled) - 1)
    return shuffled[val_count:], shuffled[:val_count]


def _sample_batch(
    dataset: AssistantOnlySFTDataset,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    indices = torch.randint(len(dataset), (batch_size,)).tolist()
    x = torch.stack([dataset[index][0] for index in indices]).to(device)
    y = torch.stack([dataset[index][1] for index in indices]).to(device)
    return x, y


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    dataset: AssistantOnlySFTDataset,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
) -> float:
    """Evaluate a fixed validation prefix without replacement sampling.

    Loss is aggregated by supervised target-token count, not by averaging
    batch means. This avoids overweighting short batches and makes repeated
    validation runs deterministic when the model is in evaluation mode.
    """
    if batch_size < 1 or eval_batches < 1:
        raise ValueError("batch_size and eval_batches must be positive")
    was_training = model.training
    model.eval()
    weighted_loss = 0.0
    supervised_tokens = 0
    batch_count = 0

    try:
        for start in range(0, len(dataset), batch_size):
            if batch_count >= eval_batches:
                break
            rows = [
                dataset[index]
                for index in range(start, min(start + batch_size, len(dataset)))
            ]
            x = torch.stack([row[0] for row in rows]).to(device)
            y = torch.stack([row[1] for row in rows]).to(device)
            token_count = int((y != -100).sum().item())
            if token_count == 0:
                continue

            _, loss = model(x, targets=y)
            if loss is None or not torch.isfinite(loss):
                raise RuntimeError("Validation loss is not finite")
            weighted_loss += float(loss.item()) * token_count
            supervised_tokens += token_count
            batch_count += 1
    finally:
        model.train(was_training)

    if supervised_tokens == 0:
        raise RuntimeError("Validation dataset contains no supervised assistant tokens")
    return weighted_loss / supervised_tokens

def validate_training_args(args: argparse.Namespace) -> None:
    """Validate SFT settings before loading a checkpoint or allocating a model."""
    positive_ints = {
        "steps": args.steps,
        "batch_size": args.batch_size,
        "eval_interval": args.eval_interval,
        "eval_batches": args.eval_batches,
        "log_interval": args.log_interval,
    }
    for name, value in positive_ints.items():
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")

    if type(args.seed) is not int or args.seed < 0:
        raise ValueError("seed must be a non-negative integer")

    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if not math.isfinite(args.grad_clip) or args.grad_clip <= 0:
        raise ValueError("grad_clip must be finite and positive")
    if not math.isfinite(args.val_split) or not 0.0 < args.val_split < 1.0:
        raise ValueError("val_split must be between 0 and 1")

    if args.device not in {None, "cpu", "cuda", "mps"}:
        raise ValueError("device must be one of: cpu, cuda, mps")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is not available")

    output_path = Path(args.output).expanduser().resolve()
    if output_path.exists() and output_path.is_dir():
        raise ValueError("output must be a file path, not an existing directory")
    protected_inputs = {
        "checkpoint": args.checkpoint,
        "tokenizer": args.tokenizer,
        "dataset": args.dataset,
    }
    for input_name, input_value in protected_inputs.items():
        input_path = Path(input_value).expanduser().resolve()
        if output_path == input_path:
            raise ValueError(
                f"output path must be different from the {input_name} path"
            )


def train(args: argparse.Namespace) -> None:
    validate_training_args(args)

    from dataclasses import asdict

    from checkpoint_utils import (
        load_model_checkpoint,
        save_checkpoint_atomic,
        sha256_file,
        validate_tokenizer_checkpoint,
    )
    from tokenizer import BPETokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        args.device or (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    )
    model, base_checkpoint = load_model_checkpoint(args.checkpoint, device)
    tokenizer = BPETokenizer.load(args.tokenizer)
    base_tokenizer_verified = validate_tokenizer_checkpoint(
        args.tokenizer, base_checkpoint
    )

    if len(tokenizer) != model.config.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary ({len(tokenizer)}) does not match checkpoint "
            f"vocabulary ({model.config.vocab_size}). Use the tokenizer paired "
            "with this checkpoint."
        )

    examples = read_jsonl(args.dataset)
    dataset_sha256 = sha256_file(args.dataset)
    train_examples, val_examples = split_examples(
        examples, args.val_split, args.seed
    )
    train_data = AssistantOnlySFTDataset(
        train_examples, tokenizer, model.config.block_size
    )
    val_data = AssistantOnlySFTDataset(
        val_examples, tokenizer, model.config.block_size
    )

    optimizer = model.configure_optimizer(
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Parameters: {model.num_parameters():,}")
    print(f"Conversations: train={len(train_examples)}, validation={len(val_examples)}")
    print(
        "Assistant-supervised blocks: "
        f"train={len(train_data)}, validation={len(val_data)}"
    )
    print(f"Starting assistant-only SFT for {args.steps} steps")

    best_val_loss = float("inf")
    for step in range(1, args.steps + 1):
        model.train()
        x, y = _sample_batch(train_data, args.batch_size, device)
        _, loss = model(x, targets=y)
        if loss is None or not torch.isfinite(loss):
            raise RuntimeError(f"Training loss became invalid at step {step}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            args.grad_clip,
            error_if_nonfinite=True,
        )
        optimizer.step()

        if step == 1 or step % args.log_interval == 0:
            print(f"step {step:5d}/{args.steps} | train loss {loss.item():.4f}")

        if step % args.eval_interval == 0 or step == args.steps:
            val_loss = evaluate(
                model, val_data, args.batch_size, args.eval_batches, device
            )
            print(f"step {step:5d} | validation loss {val_loss:.4f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint_atomic({
                    "step": step,
                    "val_loss": val_loss,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "config": asdict(model.config),
                    "tokenizer": str(Path(args.tokenizer).resolve()),
                    "tokenizer_sha256": sha256_file(args.tokenizer),
                    "base_tokenizer_fingerprint_verified": base_tokenizer_verified,
                    "training": {
                        "method": "assistant_only_sft",
                        "dataset": str(Path(args.dataset)),
                        "dataset_sha256": dataset_sha256,
                        "seed": args.seed,
                        "training_config": {
                            "steps": args.steps,
                            "batch_size": args.batch_size,
                            "learning_rate": args.learning_rate,
                            "weight_decay": args.weight_decay,
                            "grad_clip": args.grad_clip,
                            "eval_interval": args.eval_interval,
                            "eval_batches": args.eval_batches,
                            "log_interval": args.log_interval,
                            "val_split": args.val_split,
                            "seed": args.seed,
                        },
                        "train_conversations": len(train_examples),
                        "validation_conversations": len(val_examples),
                        "supervised_blocks": len(train_data),
                    },
                }, output)
                print(f"  saved best checkpoint -> {output}")

    print(f"SFT complete. Best validation loss: {best_val_loss:.4f}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Assistant-only supervised fine-tuning for MiniGPT"
    )
    parser.add_argument("--checkpoint", default="checkpoint_50mb.pt")
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--dataset", default="data/sft/train.jsonl")
    parser.add_argument("--output", default="artifacts/minigpt-sft.pt")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default=None)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    try:
        validate_training_args(arguments)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    train(arguments)
