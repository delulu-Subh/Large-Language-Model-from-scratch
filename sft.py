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
import warnings
from collections.abc import Mapping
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
    """Split by OASST message tree so related assistant turns cannot leak."""
    if not 0.0 < val_split < 1.0:
        raise ValueError("val_split must be between 0 and 1")

    grouped: dict[str, list[dict[str, Any]]] = {}
    for index, example in enumerate(examples):
        source = example.get("source")
        tree_id = (
            source.get("message_tree_id")
            if isinstance(source, Mapping)
            else None
        )
        group_id = (
            f"tree:{tree_id}"
            if isinstance(tree_id, str) and tree_id.strip()
            else f"example:{index}"
        )
        grouped.setdefault(group_id, []).append(example)

    group_ids = list(grouped)
    if len(group_ids) < 2:
        raise ValueError(
            "At least two distinct conversation trees are required for a "
            "leakage-safe train/validation split"
        )

    random.Random(seed).shuffle(group_ids)
    val_group_count = max(1, round(len(group_ids) * val_split))
    val_group_count = min(val_group_count, len(group_ids) - 1)
    train_examples = [
        example
        for group_id in group_ids[val_group_count:]
        for example in grouped[group_id]
    ]
    val_examples = [
        example
        for group_id in group_ids[:val_group_count]
        for example in grouped[group_id]
    ]
    return train_examples, val_examples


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

def _sft_mps_rng_backend():
    """Return the MPS RNG API only when it is available and complete."""
    settings = getattr(torch.backends, "mps", None)
    backend = getattr(torch, "mps", None)
    if (
        settings is None
        or not callable(getattr(settings, "is_available", None))
        or not settings.is_available()
        or not callable(getattr(backend, "get_rng_state", None))
        or not callable(getattr(backend, "set_rng_state", None))
    ):
        return None
    return backend


def capture_sft_rng_state() -> dict[str, Any]:
    """Capture the generator states used by SFT sampling and dropout."""
    mps_backend = _sft_mps_rng_backend()
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": (
            torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else []
        ),
        "torch_mps": (
            mps_backend.get_rng_state()
            if mps_backend is not None
            else None
        ),
    }


def restore_sft_rng_state(
    state: Mapping[str, Any],
    device: torch.device,
) -> None:
    """Validate and restore SFT RNG state for the selected compute device."""
    if not isinstance(state, Mapping):
        raise ValueError("SFT checkpoint RNG state must be a mapping")

    cpu_state = state.get("torch_cpu")
    if (
        not isinstance(cpu_state, torch.Tensor)
        or cpu_state.dtype != torch.uint8
        or cpu_state.ndim != 1
    ):
        raise ValueError("SFT checkpoint CPU RNG state is invalid")
    try:
        torch.Generator(device="cpu").set_state(cpu_state.detach().cpu())
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError("SFT checkpoint CPU RNG state is invalid") from exc

    cuda_states = state.get("torch_cuda", [])
    if not isinstance(cuda_states, list) or any(
        not isinstance(item, torch.Tensor)
        or item.dtype != torch.uint8
        or item.ndim != 1
        for item in cuda_states
    ):
        raise ValueError("SFT checkpoint CUDA RNG state is invalid")

    restore_cuda = (
        device.type == "cuda"
        and bool(cuda_states)
        and torch.cuda.is_available()
        and len(cuda_states) == torch.cuda.device_count()
    )
    if restore_cuda:
        try:
            for index, item in enumerate(cuda_states):
                torch.Generator(device=f"cuda:{index}").set_state(
                    item.detach().cpu()
                )
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("SFT checkpoint CUDA RNG state is invalid") from exc

    mps_state = state.get("torch_mps")
    if mps_state is not None and (
        not isinstance(mps_state, torch.Tensor)
        or mps_state.dtype != torch.uint8
        or mps_state.ndim != 1
    ):
        raise ValueError("SFT checkpoint MPS RNG state is invalid")

    mps_backend = (
        _sft_mps_rng_backend() if device.type == "mps" else None
    )
    if device.type == "mps" and mps_state is not None and mps_backend is not None:
        original_mps_state = mps_backend.get_rng_state()
        try:
            mps_backend.set_rng_state(mps_state.detach().cpu())
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("SFT checkpoint MPS RNG state is invalid") from exc
        finally:
            mps_backend.set_rng_state(original_mps_state)

    # All available state has been checked before mutating process generators.
    torch.set_rng_state(cpu_state.detach().cpu())
    if device.type == "cuda":
        if restore_cuda:
            torch.cuda.set_rng_state_all(
                [item.detach().cpu() for item in cuda_states]
            )
        else:
            warnings.warn(
                "Saved CUDA RNG state could not be restored because the current "
                "CUDA device count differs, CUDA is unavailable, or no CUDA state "
                "was saved; resumed SFT will not be bit-for-bit reproducible.",
                RuntimeWarning,
                stacklevel=2,
            )
    if device.type == "mps":
        if mps_state is not None and mps_backend is not None:
            mps_backend.set_rng_state(mps_state.detach().cpu())
        else:
            warnings.warn(
                "Saved MPS RNG state could not be restored because MPS is unavailable "
                "or no MPS state was saved; resumed SFT will not be bit-for-bit "
                "reproducible.",
                RuntimeWarning,
                stacklevel=2,
            )


def _sft_resume_checkpoint_path(output_path: str | Path) -> Path:
    """Return the sidecar path used for the latest resumable SFT state."""
    output = Path(output_path).expanduser().resolve()
    return output.with_name(f".{output.name}.resume.pt")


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
    resume_path = _sft_resume_checkpoint_path(output_path)
    if resume_path.exists() and resume_path.is_dir():
        raise ValueError("SFT recovery checkpoint path must be a file")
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
        if resume_path == input_path:
            raise ValueError(
                f"SFT recovery checkpoint path must be different from the {input_name} path"
            )
    if args.resume and not output_path.is_file() and not resume_path.is_file():
        raise FileNotFoundError(
            "SFT resume checkpoint and recovery sidecar were not found: "
            f"{output_path} and {resume_path}"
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
    # Validate the base artifact on CPU. For resume runs this temporary model
    # is discarded before the fine-tuned model/optimizer are restored.
    base_model, base_checkpoint = load_model_checkpoint(args.checkpoint, "cpu")
    base_model_config = asdict(base_model.config)
    tokenizer = BPETokenizer.load(args.tokenizer)
    base_tokenizer_verified = validate_tokenizer_checkpoint(
        args.tokenizer, base_checkpoint
    )

    if len(tokenizer) != base_model.config.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary ({len(tokenizer)}) does not match checkpoint "
            f"vocabulary ({base_model.config.vocab_size}). Use the tokenizer paired "
            "with this checkpoint."
        )

    examples = read_jsonl(args.dataset)
    dataset_sha256 = sha256_file(args.dataset)
    tokenizer_sha256 = sha256_file(args.tokenizer)
    base_checkpoint_sha256 = sha256_file(args.checkpoint)
    train_examples, val_examples = split_examples(
        examples, args.val_split, args.seed
    )
    train_data = AssistantOnlySFTDataset(
        train_examples, tokenizer, base_model.config.block_size
    )
    val_data = AssistantOnlySFTDataset(
        val_examples, tokenizer, base_model.config.block_size
    )

    output = Path(args.output).expanduser().resolve()
    resume_output = _sft_resume_checkpoint_path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not args.resume:
        # A new run must never inherit a recovery point from an older run.
        resume_output.unlink(missing_ok=True)

    training_config = {
        "split_strategy": "message_tree_id_with_singleton_fallback",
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
    }
    start_step = 0
    best_val_loss = float("inf")

    if args.resume:
        del base_model, base_checkpoint
        resume_source = resume_output if resume_output.is_file() else output
        model, resume_checkpoint = load_model_checkpoint(
            resume_source, device, include_training_state=True
        )
        saved_training = resume_checkpoint.get("training")
        if not isinstance(saved_training, Mapping) or (
            saved_training.get("method") != "assistant_only_sft"
        ):
            raise ValueError(
                "Resume file is not an assistant-only SFT checkpoint"
            )
        if asdict(model.config) != base_model_config:
            raise ValueError(
                "SFT resume checkpoint architecture does not match the base checkpoint"
            )
        if saved_training.get("base_checkpoint_sha256") != base_checkpoint_sha256:
            raise ValueError(
                "SFT resume base checkpoint fingerprint does not match the supplied checkpoint"
            )
        if saved_training.get("dataset_sha256") != dataset_sha256:
            raise ValueError(
                "SFT resume dataset fingerprint does not match the supplied dataset"
            )
        if not validate_tokenizer_checkpoint(args.tokenizer, resume_checkpoint):
            raise ValueError(
                "SFT resume checkpoint has no verified tokenizer fingerprint"
            )

        saved_config = saved_training.get("training_config")
        if not isinstance(saved_config, Mapping):
            raise ValueError("SFT resume checkpoint has no valid training configuration")
        immutable_settings = (
            "split_strategy",
            "batch_size",
            "learning_rate",
            "weight_decay",
            "grad_clip",
            "eval_interval",
            "eval_batches",
            "log_interval",
            "val_split",
            "seed",
        )
        changed = [
            name for name in immutable_settings
            if saved_config.get(name) != training_config[name]
        ]
        if changed:
            raise ValueError(
                "SFT resume settings differ from the saved run: "
                + ", ".join(changed)
            )

        start_step = resume_checkpoint.get("step")
        if type(start_step) is not int or start_step < 1:
            raise ValueError("SFT resume checkpoint step must be a positive integer")
        if args.steps <= start_step:
            raise ValueError(
                f"SFT --steps ({args.steps}) must exceed the saved step ({start_step})"
            )
        checkpoint_val_loss = resume_checkpoint.get("val_loss")
        best_val_loss = resume_checkpoint.get(
            "best_val_loss", checkpoint_val_loss
        )
        for loss_name, loss_value in (
            ("validation loss", checkpoint_val_loss),
            ("best validation loss", best_val_loss),
        ):
            if (
                isinstance(loss_value, bool)
                or not isinstance(loss_value, (int, float))
                or not math.isfinite(float(loss_value))
            ):
                raise ValueError(
                    f"SFT resume checkpoint {loss_name} must be finite"
                )
        if float(checkpoint_val_loss) < float(best_val_loss):
            raise ValueError(
                "SFT resume checkpoint best validation loss cannot exceed "
                "the current validation loss"
            )
        if (
            resume_source == resume_output
            and not output.is_file()
            and float(checkpoint_val_loss) != float(best_val_loss)
        ):
            raise ValueError(
                "SFT recovery sidecar is not the best checkpoint, but the "
                "requested output checkpoint is missing"
            )

        optimizer_state = resume_checkpoint.get("optimizer")
        if not isinstance(optimizer_state, Mapping):
            raise ValueError("SFT resume checkpoint has no optimizer state")
        rng_state = resume_checkpoint.get("rng_state")
        if not isinstance(rng_state, Mapping):
            raise ValueError("SFT resume checkpoint has no RNG state")

        optimizer = model.configure_optimizer(
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        from train import validate_optimizer_state

        validate_optimizer_state(optimizer, optimizer_state)
        optimizer.load_state_dict(optimizer_state)
        restore_sft_rng_state(rng_state, device)

        # The sidecar is written before the best-model artifact. If a process
        # stopped between those writes, complete the interrupted promotion
        # before training can overwrite the recovery point.
        if (
            resume_source == resume_output
            and float(checkpoint_val_loss) == float(best_val_loss)
        ):
            recovered_payload = dict(resume_checkpoint)
            recovered_payload["model"] = model.state_dict()
            save_checkpoint_atomic(recovered_payload, output)

        # Optimizer tensors have now been transferred to the model device.
        # Do not retain another CPU copy of the serialized training state.
        if "recovered_payload" in locals():
            del recovered_payload
        del resume_checkpoint, optimizer_state, rng_state
        print(f"Resuming assistant-only SFT from step {start_step}")
    else:
        model = base_model.to(device)
        optimizer = model.configure_optimizer(
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
        )

    print(f"Device: {device}")
    print(f"Parameters: {model.num_parameters():,}")
    print(f"Conversations: train={len(train_examples)}, validation={len(val_examples)}")
    print(
        "Assistant-supervised blocks: "
        f"train={len(train_data)}, validation={len(val_data)}"
    )
    print(
        f"Starting assistant-only SFT at step {start_step + 1} "
        f"for {args.steps} total steps"
    )

    for step in range(start_step + 1, args.steps + 1):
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
            is_best = val_loss < best_val_loss
            if is_best:
                best_val_loss = val_loss

            checkpoint_payload = {
                "step": step,
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": asdict(model.config),
                "tokenizer": str(Path(args.tokenizer).resolve()),
                "tokenizer_sha256": tokenizer_sha256,
                "base_tokenizer_fingerprint_verified": base_tokenizer_verified,
                "rng_state": capture_sft_rng_state(),
                "training": {
                    "method": "assistant_only_sft",
                    "base_checkpoint": str(Path(args.checkpoint).resolve()),
                    "base_checkpoint_sha256": base_checkpoint_sha256,
                    "dataset": str(Path(args.dataset).resolve()),
                    "dataset_sha256": dataset_sha256,
                    "seed": args.seed,
                    "device": str(device),
                    "training_config": training_config,
                    "train_conversations": len(train_examples),
                    "validation_conversations": len(val_examples),
                    "supervised_blocks": len(train_data),
                },
            }

            # Always retain the latest evaluated training state for recovery.
            # Keep --output reserved for the best validation checkpoint used
            # for inference and evaluation.
            save_checkpoint_atomic(checkpoint_payload, resume_output)
            if is_best:
                save_checkpoint_atomic(checkpoint_payload, output)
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
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume the latest recoverable SFT state for --output",
    )
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    try:
        validate_training_args(arguments)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    train(arguments)
