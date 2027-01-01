"""
train.py - Training Loop for the GPT Language Model
"""

import os
import math
import time
import warnings
import argparse
import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any
import numpy as np
import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer
from checkpoint_utils import (
    load_model_state_dict,
    read_checkpoint,
    resolve_config,
    save_checkpoint_atomic,
    sha256_file,
    validate_tokenizer_checkpoint,
)
from config import Config, build_arg_parser, get_config
from pretraining_data import (
    SPLIT_ALGORITHM,
    TOKEN_LAYOUT,
    training_text_sample,
    write_token_splits,
)


# ===========================================================================
# 0. HYPERPARAMETERS
# ===========================================================================

DATA_FILE = "data/input.jsonl"
TOKENIZER_FILE = "tokenizer.json"
TRAIN_BIN = "data/train.bin"
VAL_BIN = "data/val.bin"
TEST_BIN = "data/test.bin"
TRAIN_SPLIT = 0.8
VAL_SPLIT = 0.1
TEST_SPLIT = 0.1
EOS_TOKEN = "<|endoftext|>"
CHECKPOINT_PATH = "checkpoint.pt"
MANIFEST_FILE = "data/pretraining_manifest.json"

# Memory-mapped token arrays and document ranges are cached per process.
_DATA_CACHE: dict[str, np.memmap] = {}
_DOCUMENT_CACHE: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

# Tokenizer settings
TOKENIZER_SAMPLE_SIZE = 1_000_000
TOKENIZER_VOCAB_SIZE = 2000
MAX_DATA_CHARS = 1_012_000_000
MAX_ITERS = 50000

# Model
BLOCK_SIZE = 512
N_LAYER = 4
N_HEAD = 4
N_EMBD = 128
DROPOUT = 0.1

# Training
BATCH_SIZE = 16
SEED = 1337
BIAS = True
ACTIVE_CONFIG: dict | None = None
EVAL_INTERVAL = 500
SAVE_INTERVAL = 1000
EVAL_ITERS = 5
LOG_INTERVAL = 10

# Optimizer
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
BETA1 = 0.9
BETA2 = 0.95
GRAD_CLIP = 1.0

# LR schedule
WARMUP_ITERS = 100
LR_DECAY_ITERS = MAX_ITERS
MIN_LR = 3e-5

DEVICE = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)


# ===========================================================================
# 1. DATA PREPARATION
# ===========================================================================

def _sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _cache_signature(tokenizer_path: str, vocab_size: int) -> dict:
    """Return source metadata and tokenizer content digest for cache invalidation."""
    source = os.stat(DATA_FILE)
    tokenizer_stat = os.stat(tokenizer_path)
    return {
        "format_version": 6,
        "source_path": os.path.abspath(DATA_FILE),
        "source_size_bytes": source.st_size,
        "source_mtime_ns": source.st_mtime_ns,
        "source_sha256": _sha256_file(DATA_FILE),
        "max_data_chars": MAX_DATA_CHARS,
        "split_algorithm": SPLIT_ALGORITHM,
        "token_layout": TOKEN_LAYOUT,
        "train_split": TRAIN_SPLIT,
        "val_split": VAL_SPLIT,
        "test_split": TEST_SPLIT,
        "block_size": BLOCK_SIZE,
        "tokenizer_path": os.path.abspath(tokenizer_path),
        "tokenizer_size_bytes": tokenizer_stat.st_size,
        "tokenizer_mtime_ns": tokenizer_stat.st_mtime_ns,
        "tokenizer_sha256": _sha256_file(tokenizer_path),
        "vocab_size": vocab_size,
        "dtype": "uint16",
    }


def clear_batch_cache() -> None:
    """Close cached memory maps before replacing their files (important on Windows)."""
    for mapped in _DATA_CACHE.values():
        memory_map = getattr(mapped, "_mmap", None)
        if memory_map is not None and not memory_map.closed:
            memory_map.close()
    _DATA_CACHE.clear()
    _DOCUMENT_CACHE.clear()


def apply_config(config: Config, device: str | None = None) -> None:
    """Apply a validated Config object to the existing training pipeline."""
    global DATA_FILE, TOKENIZER_FILE, TRAIN_BIN, VAL_BIN, TEST_BIN, CHECKPOINT_PATH
    global MANIFEST_FILE, TOKENIZER_VOCAB_SIZE, TRAIN_SPLIT, VAL_SPLIT, BLOCK_SIZE
    global N_LAYER, N_HEAD, N_EMBD, DROPOUT, BIAS, BATCH_SIZE, MAX_ITERS
    global LEARNING_RATE, WEIGHT_DECAY, BETA1, BETA2, GRAD_CLIP
    global WARMUP_ITERS, LR_DECAY_ITERS, MIN_LR, EVAL_INTERVAL
    global SAVE_INTERVAL, EVAL_ITERS, LOG_INTERVAL, SEED, DEVICE, ACTIVE_CONFIG

    config.validate()
    clear_batch_cache()

    DATA_FILE = config.paths.raw_text
    TOKENIZER_FILE = config.paths.tokenizer
    TRAIN_BIN = config.paths.train_bin
    VAL_BIN = config.paths.val_bin
    TEST_BIN = config.paths.test_bin
    CHECKPOINT_PATH = config.paths.checkpoint
    MANIFEST_FILE = os.path.join(config.paths.data_dir, "pretraining_manifest.json")

    TOKENIZER_VOCAB_SIZE = config.model.vocab_size
    VAL_SPLIT = config.train.val_split
    TRAIN_SPLIT = 1.0 - VAL_SPLIT - TEST_SPLIT
    if not 0.0 < TRAIN_SPLIT < 1.0:
        raise ValueError(
            "val_split must leave a positive training fraction after the 10% test split"
        )
    BLOCK_SIZE = config.model.block_size
    N_LAYER = config.model.n_layer
    N_HEAD = config.model.n_head
    N_EMBD = config.model.n_embd
    DROPOUT = config.model.dropout
    BIAS = config.model.bias

    BATCH_SIZE = config.train.batch_size
    MAX_ITERS = config.train.max_iters
    LEARNING_RATE = config.train.lr
    WEIGHT_DECAY = config.train.weight_decay
    BETA1 = config.train.beta1
    BETA2 = config.train.beta2
    GRAD_CLIP = config.train.grad_clip
    WARMUP_ITERS = config.train.warmup_iters
    LR_DECAY_ITERS = config.train.lr_decay_iters
    MIN_LR = config.train.min_lr
    EVAL_INTERVAL = config.train.eval_interval
    SAVE_INTERVAL = config.train.save_interval
    EVAL_ITERS = config.train.eval_iters
    LOG_INTERVAL = config.train.log_interval
    SEED = config.train.seed
    if device:
        if device not in {"cpu", "cuda", "mps"}:
            raise ValueError("device must be one of: cpu, cuda, mps")
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ValueError("MPS was requested but is not available")
        DEVICE = device

    ACTIVE_CONFIG = config.to_dict()


def prepare_data() -> int:
    """Build bounded-memory, document-level train/validation/test token files."""
    global TOKENIZER_VOCAB_SIZE
    if (
        isinstance(TOKENIZER_VOCAB_SIZE, bool)
        or not isinstance(TOKENIZER_VOCAB_SIZE, int)
        or not 256 <= TOKENIZER_VOCAB_SIZE <= np.iinfo(np.uint16).max
    ):
        raise ValueError(
            "byte-BPE vocab size must be between 256 and 65,535 so the "
            "reserved EOS token also fits in uint16 storage"
        )
    for path in (
        DATA_FILE, TOKENIZER_FILE, TRAIN_BIN, VAL_BIN, TEST_BIN, MANIFEST_FILE
    ):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE}. Pretraining input must be JSONL "
            "with one complete document per line and stable 'id' and 'text' fields."
        )

    tokenizer_was_present = os.path.exists(TOKENIZER_FILE)
    tokenizer_needs_save = not tokenizer_was_present
    if tokenizer_was_present:
        print(f"Loading tokenizer from {TOKENIZER_FILE} ...")
        tok = BPETokenizer.load(TOKENIZER_FILE)
        if len(tok.vocab) != TOKENIZER_VOCAB_SIZE:
            raise ValueError(
                f"Existing tokenizer has {len(tok.vocab)} byte-BPE tokens, but "
                f"the selected configuration requests {TOKENIZER_VOCAB_SIZE}. "
                "Use the matching vocabulary size or a new --tokenizer path."
            )
    else:
        print("No tokenizer found - training a new tokenizer on training documents only ...")
        sample_text = training_text_sample(
            DATA_FILE,
            max_chars=TOKENIZER_SAMPLE_SIZE,
            max_data_chars=MAX_DATA_CHARS,
            train_fraction=TRAIN_SPLIT,
            validation_fraction=VAL_SPLIT,
        )
        print(
            f"Training tokenizer on training-only sample "
            f"({len(sample_text) / 1_000_000:.2f} million characters)"
        )
        tok = BPETokenizer()
        tok.train(sample_text, vocab_size=TOKENIZER_VOCAB_SIZE, verbose=False)
        del sample_text
        if len(tok.vocab) != TOKENIZER_VOCAB_SIZE:
            print(
                f"Warning: the corpus produced {len(tok.vocab)} byte-BPE tokens, "
                f"fewer than the requested {TOKENIZER_VOCAB_SIZE}."
            )
            TOKENIZER_VOCAB_SIZE = len(tok.vocab)
            if ACTIVE_CONFIG is not None:
                ACTIVE_CONFIG["model"]["vocab_size"] = len(tok.vocab)

    eos_token_id = tok.eos_token_id
    if eos_token_id is None:
        eos_token_id = tok.add_special_token(EOS_TOKEN)
        tokenizer_needs_save = True
    if tokenizer_needs_save:
        tok.save(TOKENIZER_FILE)

    vocab_size = len(tok)
    if ACTIVE_CONFIG is not None:
        ACTIVE_CONFIG["model"]["vocab_size"] = vocab_size
    if vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError(
            f"Vocabulary size {vocab_size} exceeds uint16 token storage capacity"
        )
    if not (
        0.0 < TRAIN_SPLIT < 1.0
        and 0.0 < VAL_SPLIT < 1.0
        and 0.0 < TEST_SPLIT < 1.0
        and math.isclose(TRAIN_SPLIT + VAL_SPLIT + TEST_SPLIT, 1.0)
    ):
        raise ValueError("Train, validation, and test split fractions must sum to 1")

    signature = _cache_signature(TOKENIZER_FILE, vocab_size)
    signature["eos_token_id"] = eos_token_id
    token_paths = {"train": TRAIN_BIN, "val": VAL_BIN, "test": TEST_BIN}
    if (
        all(os.path.isfile(path) for path in token_paths.values())
        and os.path.isfile(MANIFEST_FILE)
    ):
        try:
            with open(MANIFEST_FILE, "r", encoding="utf-8") as manifest_file:
                manifest = json.load(manifest_file)
            split_metadata = manifest["splits"]
            cache_valid = manifest.get("signature") == signature
            for split, path in token_paths.items():
                metadata = split_metadata[split]
                tokens = int(metadata["tokens"])
                ranges_valid = _valid_document_ranges(metadata, tokens)
                cache_valid = cache_valid and (
                    os.path.getsize(path) == tokens * 2
                    and manifest.get(f"{split}_sha256") == _sha256_file(path)
                    and ranges_valid
                )
            if cache_valid:
                print(
                    "Token cache matches the JSONL source, tokenizer, EOS token, "
                    "document split algorithm, and all three token files."
                )
                return vocab_size
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            pass

    print(f"Tokenising complete JSONL documents from {DATA_FILE} ...")
    clear_batch_cache()
    # The manifest is the commit marker for all three files. Remove it before
    # replacing the first file so an interrupted update cannot look complete.
    if os.path.exists(MANIFEST_FILE):
        os.remove(MANIFEST_FILE)

    split_stats = write_token_splits(
        DATA_FILE,
        tok,
        TRAIN_BIN,
        VAL_BIN,
        TEST_BIN,
        eos_token_id=eos_token_id,
        block_size=BLOCK_SIZE,
        max_data_chars=MAX_DATA_CHARS,
        train_fraction=TRAIN_SPLIT,
        validation_fraction=VAL_SPLIT,
    )
    manifest = {"signature": signature, **split_stats}
    for split, path in token_paths.items():
        manifest[f"{split}_sha256"] = _sha256_file(path)

    manifest_temporary = MANIFEST_FILE + ".tmp"
    try:
        with open(manifest_temporary, "w", encoding="utf-8") as manifest_file:
            json.dump(manifest, manifest_file, indent=2)
            manifest_file.flush()
            os.fsync(manifest_file.fileno())
        os.replace(manifest_temporary, MANIFEST_FILE)
    finally:
        if os.path.exists(manifest_temporary):
            os.remove(manifest_temporary)

    for split, split_info in split_stats["splits"].items():
        print(
            f"  {split}: {split_info['documents']:,} documents, "
            f"{split_info['tokens']:,} tokens -> {token_paths[split]}"
        )
    clear_batch_cache()
    return vocab_size

# ===========================================================================
# 2. BATCH SAMPLER
# ===========================================================================

def _valid_document_ranges(metadata: dict, token_count: int) -> bool:
    """Validate contiguous document offsets against a flattened token file."""
    if not isinstance(metadata, dict):
        return False
    documents = metadata.get("documents")
    ranges = metadata.get("ranges")
    if (
        type(documents) is not int
        or documents < 1
        or not isinstance(ranges, list)
        or len(ranges) != documents
        or type(token_count) is not int
        or token_count < 2
    ):
        return False

    expected_offset = 0
    valid_starts = 0
    for item in ranges:
        if not isinstance(item, dict):
            return False
        offset = item.get("offset")
        length = item.get("length")
        document_id = item.get("id")
        if (
            not isinstance(document_id, str)
            or not document_id
            or type(offset) is not int
            or type(length) is not int
            or length < 2
            or offset != expected_offset
        ):
            return False
        expected_offset += length
        valid_starts += length - 1
    return expected_offset == token_count and valid_starts > 0


def _load_document_sampling_index(
    split: str,
    token_path: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load compact per-document offsets and cumulative valid-start counts."""
    if token_path not in _DOCUMENT_CACHE:
        with open(MANIFEST_FILE, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        metadata = manifest.get("splits", {}).get(split)
        if not isinstance(metadata, dict):
            raise ValueError(f"Pretraining manifest has no {split!r} split metadata")
        ranges = metadata.get("ranges")
        token_count = int(metadata.get("tokens", -1))
        if not _valid_document_ranges(metadata, token_count):
            raise ValueError(
                f"Pretraining manifest contains invalid {split!r} document ranges"
            )

        offsets = np.asarray(
            [item["offset"] for item in ranges],
            dtype=np.int64,
        )
        lengths = np.asarray(
            [item["length"] for item in ranges],
            dtype=np.int64,
        )
        cumulative_starts = np.cumsum(lengths - 1, dtype=np.int64)
        _DOCUMENT_CACHE[token_path] = (
            offsets,
            lengths,
            cumulative_starts,
        )
    return _DOCUMENT_CACHE[token_path]


def get_batch(split: str, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample causal blocks without crossing document boundaries."""
    if split not in {"train", "val", "test"}:
        raise ValueError("split must be 'train', 'val', or 'test'")

    path = os.path.abspath({
        "train": TRAIN_BIN,
        "val": VAL_BIN,
        "test": TEST_BIN,
    }[split])
    if path not in _DATA_CACHE:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Token file not found: {path}")
        _DATA_CACHE[path] = np.memmap(path, dtype=np.uint16, mode="r")
    data = _DATA_CACHE[path]

    offsets, lengths, cumulative_starts = _load_document_sampling_index(
        split,
        path,
    )
    total_starts = int(cumulative_starts[-1])
    draws = torch.randint(
        0,
        total_starts,
        (BATCH_SIZE,),
        dtype=torch.int64,
    ).numpy()
    document_indices = np.searchsorted(
        cumulative_starts,
        draws,
        side="right",
    )
    previous_cumulative = np.zeros_like(cumulative_starts)
    previous_cumulative[1:] = cumulative_starts[:-1]
    local_starts = draws - previous_cumulative[document_indices]

    absolute_starts = offsets[document_indices] + local_starts
    document_ends = offsets[document_indices] + lengths[document_indices]
    valid_lengths = np.minimum(
        BLOCK_SIZE,
        lengths[document_indices] - local_starts - 1,
    )

    # Gather within each selected document only. Short documents are padded
    # by repeating their final token; corresponding targets are ignored.
    positions = np.arange(BLOCK_SIZE + 1, dtype=np.int64)
    indices = np.minimum(
        absolute_starts[:, None] + positions[None, :],
        document_ends[:, None] - 1,
    )
    batch_array = np.asarray(data[indices], dtype=np.int64)
    input_array = batch_array[:, :-1].copy()
    target_array = batch_array[:, 1:].copy()
    target_mask = (
        np.arange(BLOCK_SIZE, dtype=np.int64)[None, :]
        < valid_lengths[:, None]
    )
    target_array[~target_mask] = -100

    x = torch.from_numpy(input_array)
    y = torch.from_numpy(target_array)

    if device == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)

    return x, y

# ===========================================================================
# 3. LEARNING RATE SCHEDULE
# ===========================================================================

def get_lr(step: int) -> float:
    if step < WARMUP_ITERS:
        return LEARNING_RATE * (step + 1) / WARMUP_ITERS

    if step > LR_DECAY_ITERS:
        return MIN_LR

    progress = (step - WARMUP_ITERS) / (LR_DECAY_ITERS - WARMUP_ITERS)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return MIN_LR + coeff * (LEARNING_RATE - MIN_LR)


# ===========================================================================
# 4. EVALUATION
# ===========================================================================

def perplexity_from_loss(loss: float) -> float:
    """Convert a finite non-negative cross-entropy loss to perplexity."""
    if (
        isinstance(loss, bool)
        or not isinstance(loss, (int, float))
        or not math.isfinite(float(loss))
        or float(loss) < 0.0
    ):
        raise ValueError("cross-entropy loss must be a finite non-negative number")
    try:
        return math.exp(float(loss))
    except OverflowError:
        return math.inf


@torch.no_grad()
def estimate_loss(model: GPT, device: str) -> dict[str, float]:
    was_training = model.training
    model.eval()
    out = {}

    try:
        for split in ("train", "val"):
            losses = torch.zeros(EVAL_ITERS)

            for k in range(EVAL_ITERS):
                x, y = get_batch(split, device)
                _, loss = model(x, targets=y)
                if loss is None or not torch.isfinite(loss).all():
                    raise RuntimeError(
                        f"{split} loss became non-finite during evaluation"
                    )
                losses[k] = loss.item()

            out[split] = losses.mean().item()

        return out
    finally:
        model.train(was_training)


@torch.no_grad()
def estimate_test_loss(model: GPT, device: str) -> float:
    """Evaluate only the independent test documents after training completes."""
    was_training = model.training
    model.eval()
    try:
        losses = torch.zeros(EVAL_ITERS)
        for index in range(EVAL_ITERS):
            x, y = get_batch("test", device)
            _, loss = model(x, targets=y)
            if loss is None or not torch.isfinite(loss).all():
                raise RuntimeError("test loss became non-finite during evaluation")
            losses[index] = loss.item()
        return losses.mean().item()
    finally:
        model.train(was_training)


# ===========================================================================
# 5. CHECKPOINTS
# ===========================================================================


def seed_training_rng(seed: int) -> None:
    """Seed NumPy and PyTorch when reproducibility is enabled.

    A seed of zero is the documented opt-out: preserve the process RNG state.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if seed == 0:
        return
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _available_mps_rng_backend():
    """Return the MPS RNG API only when this process can use an MPS device."""
    backend = getattr(torch, "mps", None)
    backend_settings = getattr(torch.backends, "mps", None)
    is_available = getattr(backend_settings, "is_available", None)
    if (
        backend is None
        or not callable(is_available)
        or not is_available()
        or not callable(getattr(backend, "get_rng_state", None))
        or not callable(getattr(backend, "set_rng_state", None))
    ):
        return None
    return backend


def capture_rng_state() -> dict:
    """Capture serializable NumPy and accelerator RNG states for exact resume."""
    numpy_name, numpy_keys, numpy_position, has_gauss, cached_gaussian = np.random.get_state()
    mps_backend = _available_mps_rng_backend()
    return {
        "numpy": {
            "bit_generator": str(numpy_name),
            "keys": numpy_keys.astype(np.uint32).tolist(),
            "position": int(numpy_position),
            "has_gauss": int(has_gauss),
            "cached_gaussian": float(cached_gaussian),
        },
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


def validate_rng_state(state: dict | None) -> bool:
    """Validate serialized RNG metadata without mutating process generators."""
    if state is None:
        return False
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint RNG state must be a dictionary")
    if not state:
        # Empty mappings are accepted for compatibility with early checkpoints
        # that represented the absence of serialized RNG state this way.
        return False

    numpy_state = state.get("numpy")
    if numpy_state is not None:
        if not isinstance(numpy_state, Mapping):
            raise ValueError("Checkpoint NumPy RNG state must be a dictionary")
        try:
            cached_gaussian = float(numpy_state["cached_gaussian"])
            if not math.isfinite(cached_gaussian):
                raise ValueError("cached Gaussian value must be finite")
            validation_rng = np.random.RandomState(0)
            validation_rng.set_state((
                numpy_state["bit_generator"],
                np.asarray(numpy_state["keys"], dtype=np.uint32),
                int(numpy_state["position"]),
                int(numpy_state["has_gauss"]),
                cached_gaussian,
            ))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Checkpoint NumPy RNG state is invalid") from exc

    cpu_state = state.get("torch_cpu")
    if cpu_state is not None:
        if (
            not isinstance(cpu_state, torch.Tensor)
            or cpu_state.dtype != torch.uint8
            or cpu_state.ndim != 1
        ):
            raise ValueError("Checkpoint CPU RNG state must be a one-dimensional uint8 tensor")
        try:
            torch.Generator(device="cpu").set_state(cpu_state.detach().cpu())
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("Checkpoint CPU RNG state is invalid") from exc

    cuda_states = state.get("torch_cuda", [])
    if cuda_states is not None:
        if not isinstance(cuda_states, list):
            raise ValueError("Checkpoint CUDA RNG state must be a list")
        for item in cuda_states:
            if (
                not isinstance(item, torch.Tensor)
                or item.dtype != torch.uint8
                or item.ndim != 1
            ):
                raise ValueError("Checkpoint CUDA RNG states must be one-dimensional uint8 tensors")

        if (
            cuda_states
            and torch.cuda.is_available()
            and len(cuda_states) == torch.cuda.device_count()
        ):
            try:
                for index, item in enumerate(cuda_states):
                    torch.Generator(device=f"cuda:{index}").set_state(
                        item.detach().cpu()
                    )
            except (RuntimeError, TypeError, ValueError) as exc:
                raise ValueError("Checkpoint CUDA RNG state is invalid") from exc

    mps_state = state.get("torch_mps")
    if mps_state is not None:
        if (
            not isinstance(mps_state, torch.Tensor)
            or mps_state.dtype != torch.uint8
            or mps_state.ndim != 1
        ):
            raise ValueError(
                "Checkpoint MPS RNG state must be a one-dimensional uint8 tensor"
            )

        mps_backend = _available_mps_rng_backend()
        if mps_backend is not None:
            # MPS exposes the default generator rather than an independent
            # torch.Generator. Validate its opaque state against the backend,
            # then restore the live state before touching model/optimizer data.
            original_mps_state = mps_backend.get_rng_state()
            try:
                mps_backend.set_rng_state(mps_state.detach().cpu())
            except (RuntimeError, TypeError, ValueError) as exc:
                raise ValueError("Checkpoint MPS RNG state is invalid") from exc
            finally:
                mps_backend.set_rng_state(original_mps_state)

    return True


def validate_optimizer_state(
    optimizer: torch.optim.Optimizer,
    state: Mapping[str, Any],
) -> None:
    """Validate AdamW checkpoint slots before loading them into live parameters."""
    if not isinstance(state, Mapping):
        raise ValueError("Checkpoint optimizer state must be a mapping")

    saved_state = state.get("state")
    saved_groups = state.get("param_groups")
    if not isinstance(saved_state, Mapping):
        raise ValueError("Checkpoint optimizer slots must be a mapping")
    if not isinstance(saved_groups, list):
        raise ValueError("Checkpoint optimizer parameter groups must be a list")

    current_groups = optimizer.param_groups
    if len(saved_groups) != len(current_groups):
        raise ValueError(
            "Checkpoint optimizer parameter-group count does not match the current optimizer"
        )

    parameters_by_id: dict[Any, torch.Tensor] = {}
    for group_index, (saved_group, current_group) in enumerate(
        zip(saved_groups, current_groups)
    ):
        if not isinstance(saved_group, Mapping):
            raise ValueError(
                f"Checkpoint optimizer group {group_index} must be a mapping"
            )
        saved_parameters = saved_group.get("params")
        current_parameters = current_group.get("params")
        if (
            not isinstance(saved_parameters, list)
            or not isinstance(current_parameters, list)
            or len(saved_parameters) != len(current_parameters)
        ):
            raise ValueError(
                f"Checkpoint optimizer group {group_index} has an incompatible parameter list"
            )

        for parameter_id, parameter in zip(saved_parameters, current_parameters):
            if parameter_id in parameters_by_id:
                raise ValueError("Checkpoint optimizer contains duplicate parameter IDs")
            if not isinstance(parameter, torch.Tensor):
                raise ValueError("Current optimizer contains an invalid parameter")
            parameters_by_id[parameter_id] = parameter

        for name, minimum, strict in (
            ("lr", 0.0, False),
            ("weight_decay", 0.0, False),
            ("eps", 0.0, True),
        ):
            value = saved_group.get(name)
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or (float(value) <= minimum if strict else float(value) < minimum)
            ):
                raise ValueError(
                    f"Checkpoint optimizer {name} must be a finite "
                    f"{'positive' if strict else 'non-negative'} number"
                )

        betas = saved_group.get("betas")
        if betas is not None and (
            not isinstance(betas, (tuple, list))
            or len(betas) != 2
            or any(
                isinstance(beta, bool)
                or not isinstance(beta, (int, float))
                or not math.isfinite(float(beta))
                or not 0.0 <= float(beta) < 1.0
                for beta in betas
            )
        ):
            raise ValueError("Checkpoint optimizer betas must be finite values in [0, 1)")

    unknown_ids = set(saved_state) - set(parameters_by_id)
    if unknown_ids:
        raise ValueError("Checkpoint optimizer contains state for unknown parameters")

    moment_names = {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"}
    for parameter_id, parameter_state in saved_state.items():
        if not isinstance(parameter_state, Mapping):
            raise ValueError("Checkpoint optimizer parameter state must be a mapping")
        parameter = parameters_by_id[parameter_id]
        for name, value in parameter_state.items():
            if not isinstance(value, torch.Tensor):
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(float(value))
                ):
                    raise ValueError(
                        f"Checkpoint optimizer state {name!r} must be a finite number or tensor"
                    )
                continue

            if name in moment_names and value.shape != parameter.shape:
                raise ValueError(
                    f"Checkpoint optimizer moment {name!r} has an incompatible shape"
                )
            if name == "step" and value.numel() != 1:
                raise ValueError("Checkpoint optimizer step state must be scalar")
            if (value.is_floating_point() or value.is_complex()) and not bool(
                torch.isfinite(value).all().item()
            ):
                raise ValueError(
                    f"Checkpoint optimizer state {name!r} contains non-finite values"
                )


def restore_rng_state(state: dict | None) -> bool:
    """Restore saved RNG state. Return False for legacy checkpoints."""
    if not validate_rng_state(state):
        return False

    numpy_state = state.get("numpy")
    if isinstance(numpy_state, Mapping):
        np.random.set_state((
            numpy_state["bit_generator"],
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        ))

    cpu_state = state.get("torch_cpu")
    if isinstance(cpu_state, torch.Tensor):
        torch.set_rng_state(cpu_state.cpu())

    cuda_states = state.get("torch_cuda")
    cuda_available = torch.cuda.is_available()
    if isinstance(cuda_states, list) and cuda_states:
        if (
            cuda_available
            and len(cuda_states) == torch.cuda.device_count()
            and all(isinstance(item, torch.Tensor) for item in cuda_states)
        ):
            torch.cuda.set_rng_state_all([item.cpu() for item in cuda_states])
        else:
            warnings.warn(
                "Saved CUDA RNG state could not be restored because CUDA is "
                "unavailable or the device count differs. Resume will not be "
                "bit-for-bit reproducible.",
                RuntimeWarning,
                stacklevel=2,
            )
    elif cuda_available:
        warnings.warn(
            "Checkpoint has no CUDA RNG state for the available CUDA device. "
            "Resume will not be bit-for-bit reproducible.",
            RuntimeWarning,
            stacklevel=2,
        )

    mps_state = state.get("torch_mps")
    mps_backend = _available_mps_rng_backend()
    if mps_backend is not None:
        if isinstance(mps_state, torch.Tensor):
            mps_backend.set_rng_state(mps_state.cpu())
        else:
            warnings.warn(
                "Checkpoint has no MPS RNG state for the available MPS device. "
                "Resume will not be bit-for-bit reproducible.",
                RuntimeWarning,
                stacklevel=2,
            )
    elif isinstance(mps_state, torch.Tensor):
        warnings.warn(
            "Saved MPS RNG state could not be restored because MPS is "
            "unavailable. Resume will not be bit-for-bit reproducible.",
            RuntimeWarning,
            stacklevel=2,
        )

    return True


def _best_checkpoint_path() -> Path:
    """Return the inference/SFT checkpoint path paired with the resume file."""
    checkpoint = Path(CHECKPOINT_PATH).expanduser()
    suffix = checkpoint.suffix or ".pt"
    stem = checkpoint.stem if checkpoint.suffix else checkpoint.name
    return checkpoint.with_name(f"{stem}.best{suffix}")


def save_checkpoint(
    model: GPT,
    optimizer: torch.optim.Optimizer,
    step: int,
    val_loss: float,
    rng_state: dict | None = None,
    best_val_loss: float | None = None,
) -> None:
    if type(step) is not int or step < 0:
        raise ValueError("step must be a non-negative integer")
    if (
        isinstance(val_loss, bool)
        or not isinstance(val_loss, (int, float))
        or not math.isfinite(float(val_loss))
    ):
        raise ValueError("val_loss must be a finite number")

    # Keep the current checkpoint's score distinct from the best score observed
    # across the full run. Periodic resume checkpoints may be worse than the
    # historical best, but must not reset the selection threshold on resume.
    recorded_best_val_loss = (
        val_loss if best_val_loss is None else best_val_loss
    )
    if (
        isinstance(recorded_best_val_loss, bool)
        or not isinstance(recorded_best_val_loss, (int, float))
        or not math.isfinite(float(recorded_best_val_loss))
    ):
        raise ValueError("best_val_loss must be a finite number")
    if float(recorded_best_val_loss) > float(val_loss):
        raise ValueError("best_val_loss cannot exceed the checkpoint val_loss")

    save_checkpoint_atomic({
        "step": step,
        "val_loss": float(val_loss),
        "best_val_loss": float(recorded_best_val_loss),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        # Plain dictionaries remain compatible with PyTorch's restricted
        # weights-only loader and do not require unpickling a Python class.
        "config": asdict(model.config),
        "training_config": ACTIVE_CONFIG,
        "tokenizer": os.path.abspath(TOKENIZER_FILE),
        "tokenizer_sha256": sha256_file(TOKENIZER_FILE),
        "rng_state": rng_state if rng_state is not None else capture_rng_state(),
    }, CHECKPOINT_PATH)

    # Keep the resumable checkpoint pointed at the latest training state, but
    # preserve a separate inference checkpoint whenever validation improves.
    # Periodic recovery saves and the final save must not overwrite the best
    # weights with a later, worse model state.
    if float(val_loss) <= float(recorded_best_val_loss):
        best_path = _best_checkpoint_path()
        save_checkpoint_atomic({
            "step": step,
            "val_loss": float(val_loss),
            "best_val_loss": float(recorded_best_val_loss),
            "model": model.state_dict(),
            "config": asdict(model.config),
            "tokenizer": os.path.abspath(TOKENIZER_FILE),
            "tokenizer_sha256": sha256_file(TOKENIZER_FILE),
            "training": {
                "method": "causal_lm_pretraining",
                "training_config": ACTIVE_CONFIG,
            },
            "checkpoint_kind": "best_validation",
        }, best_path)
        print(
            f"  [best inference checkpoint saved -> {best_path} "
            f"step={step} val_loss={float(val_loss):.4f}]"
        )

    print(
        f"  [checkpoint saved -> {CHECKPOINT_PATH} "
        f"step={step} val_loss={float(val_loss):.4f}]"
    )


def load_checkpoint(
    model: GPT,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> tuple[int, float]:
    # Stage serialized tensors on CPU; model and optimizer loaders copy only
    # the state they need to the selected device after validation.
    ckpt = read_checkpoint(CHECKPOINT_PATH, "cpu")
    if not isinstance(ckpt, Mapping):
        raise ValueError("Checkpoint must contain a mapping")

    # Validate checkpoint metadata before mutating the live model, optimizer or
    # process RNG state. Failed resumes must leave the caller's training state
    # untouched.
    step = ckpt.get("step")
    if type(step) is not int or step < 0:
        raise ValueError("Checkpoint step must be a non-negative integer")

    val_loss = ckpt.get("val_loss")
    if (
        isinstance(val_loss, bool)
        or not isinstance(val_loss, (int, float))
        or not math.isfinite(float(val_loss))
    ):
        raise ValueError("Checkpoint val_loss must be a finite number")

    saved_best_val_loss = ckpt.get("best_val_loss", val_loss)
    if (
        isinstance(saved_best_val_loss, bool)
        or not isinstance(saved_best_val_loss, (int, float))
        or not math.isfinite(float(saved_best_val_loss))
    ):
        raise ValueError("Checkpoint best_val_loss must be a finite number")
    if float(saved_best_val_loss) > float(val_loss):
        raise ValueError("Checkpoint best_val_loss cannot exceed val_loss")

    if not isinstance(ckpt.get("model"), Mapping):
        raise ValueError("Checkpoint model weights must be a state-dictionary mapping")
    if not isinstance(ckpt.get("optimizer"), Mapping):
        raise ValueError("Checkpoint optimizer state must be a mapping")
    validate_optimizer_state(optimizer, ckpt["optimizer"])
    validate_rng_state(ckpt.get("rng_state"))

    saved_config = resolve_config(ckpt.get("config"))
    current_config = asdict(model.config)
    saved_config_dict = asdict(saved_config)
    mismatches = {
        key: (saved_config_dict.get(key), current_config.get(key))
        for key in current_config
        if saved_config_dict.get(key) != current_config.get(key)
    }
    if mismatches:
        details = ", ".join(
            f"{key}: checkpoint={saved!r}, requested={current!r}"
            for key, (saved, current) in mismatches.items()
        )
        raise ValueError(
            "Cannot resume because the requested model architecture differs "
            f"from the checkpoint ({details}). Use a matching config or start "
            "a new training run."
        )

    if ckpt.get("tokenizer_sha256") is not None:
        validate_tokenizer_checkpoint(TOKENIZER_FILE, ckpt)
    else:
        print(
            "Warning: this legacy checkpoint has no tokenizer fingerprint; "
            "only the vocabulary-size check can be performed."
        )

    load_model_state_dict(model, ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if restore_rng_state(ckpt.get("rng_state")):
        print("Restored NumPy/PyTorch RNG state from checkpoint.")
    else:
        print(
            "Warning: this legacy checkpoint has no RNG state; "
            "the resumed run will not be bit-for-bit reproducible."
        )

    print(
        f"Resumed from {CHECKPOINT_PATH} "
        f"(step={step}, val_loss={float(val_loss):.4f}, "
        f"best_val_loss={float(saved_best_val_loss):.4f})"
    )

    return step, float(saved_best_val_loss)


# ===========================================================================
# 6. TRAINING LOOP
# ===========================================================================

def train(resume: bool = False) -> None:
    print(f"Device: {DEVICE}")
    seed_training_rng(SEED)

    vocab_size = prepare_data()
    print(f"Vocabulary size: {vocab_size}")

    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=BLOCK_SIZE,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        n_embd=N_EMBD,
        dropout=DROPOUT,
        bias=BIAS,
    )

    model = GPT(config).to(DEVICE)

    optimizer = model.configure_optimizer(
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(BETA1, BETA2),
    )

    start_step = 0
    best_val_loss = float("inf")

    if resume and os.path.exists(CHECKPOINT_PATH):
        start_step, best_val_loss = load_checkpoint(model, optimizer, DEVICE)
    elif resume:
        print(f"No checkpoint found at {CHECKPOINT_PATH} - starting fresh.")

    if start_step >= MAX_ITERS:
        raise ValueError(
            f"Checkpoint step {start_step} has already reached the requested "
            f"MAX_ITERS={MAX_ITERS}. Increase --max_iters or start a new run."
        )

    print(f"\nStarting training for {MAX_ITERS} steps ...\n")
    t0 = time.time()
    log_window_start = time.perf_counter()
    updates_since_log = 0

    for step in range(start_step, MAX_ITERS):
        lr = get_lr(step)

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if step % EVAL_INTERVAL == 0:
            # Save the RNG state from before validation. On resume the loop
            # repeats validation at this same step, consuming the same NumPy
            # batch draws before it reaches the next training batch.
            evaluation_rng_state = capture_rng_state()
            losses = estimate_loss(model, DEVICE)
            elapsed = time.time() - t0

            print(
                f"step {step:5d}/{MAX_ITERS} | "
                f"train loss {losses['train']:.4f} "
                f"(ppl {perplexity_from_loss(losses['train']):.2f}) | "
                f"val loss {losses['val']:.4f} "
                f"(ppl {perplexity_from_loss(losses['val']):.2f}) | "
                f"lr {lr:.2e} | "
                f"time {elapsed:.1f}s"
            )

            improved = losses["val"] < best_val_loss
            if improved:
                best_val_loss = losses["val"]

            if DEVICE == "cuda":
                torch.cuda.synchronize()
            log_window_start = time.perf_counter()
            updates_since_log = 0

            periodic_save_due = (
                step > 0 and step % SAVE_INTERVAL == 0
            )
            # Evaluate only once when intervals overlap, but still honour the
            # periodic checkpoint schedule if this validation did not improve.
            if improved or periodic_save_due:
                save_checkpoint(
                    model, optimizer, step, losses["val"],
                    rng_state=evaluation_rng_state,
                    best_val_loss=best_val_loss,
                )

        elif step > 0 and step % SAVE_INTERVAL == 0:
            # Resume starts at this same step and re-enters this save branch,
            # so preserve the RNG state from before validation to replay the
            # same validation draws before the next training batch.
            evaluation_rng_state = capture_rng_state()
            losses = estimate_loss(model, DEVICE)
            best_val_loss = min(best_val_loss, losses["val"])
            save_checkpoint(
                model, optimizer, step, losses["val"],
                rng_state=evaluation_rng_state,
                best_val_loss=best_val_loss,
            )

        x, y = get_batch("train", DEVICE)
        _, loss = model(x, targets=y)
        if loss is None or not torch.isfinite(loss).all():
            raise RuntimeError(
                f"Training loss became non-finite at step {step}"
            )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Check gradient finiteness even when clipping is disabled. An
        # infinite limit preserves gradients while error_if_nonfinite still
        # prevents a corrupted optimizer update.
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP if GRAD_CLIP > 0 else math.inf,
            error_if_nonfinite=True,
        )

        optimizer.step()
        updates_since_log += 1

        if step % LOG_INTERVAL == 0:
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            dt = max(time.perf_counter() - log_window_start, 1e-9)
            tokens_per_sec = (
                BATCH_SIZE * BLOCK_SIZE * updates_since_log
            ) / dt
            log_window_start = time.perf_counter()
            updates_since_log = 0

            print(
                f"  step {step:5d} | loss {loss.item():.4f} | "
                f"lr {lr:.2e} | {tokens_per_sec:,.0f} tok/s"
            )

    # A resumed run evaluates again before taking the training batch at an
    # evaluation boundary. Preserve the pre-evaluation RNG state in that case
    # so the repeated validation consumes exactly the same batches. Otherwise
    # there is no matching evaluation at the next step, so retain post-eval RNG.
    final_evaluation_rng_state = capture_rng_state()
    losses = estimate_loss(model, DEVICE)
    final_checkpoint_rng_state = (
        final_evaluation_rng_state
        if (
            MAX_ITERS % EVAL_INTERVAL == 0
            or MAX_ITERS % SAVE_INTERVAL == 0
        )
        else capture_rng_state()
    )
    # The held-out test evaluation is deliberately outside the persisted
    # training RNG stream; it must not alter an exact-resume checkpoint.
    test_loss = estimate_test_loss(model, DEVICE)

    print("\nTraining complete.")
    print(
        f"Final train loss: {losses['train']:.4f} "
        f"(ppl {perplexity_from_loss(losses['train']):.2f}) | "
        f"Final val loss: {losses['val']:.4f} "
        f"(ppl {perplexity_from_loss(losses['val']):.2f}) | "
        f"Independent test loss: {test_loss:.4f} "
        f"(ppl {perplexity_from_loss(test_loss):.2f})"
    )

    best_val_loss = min(best_val_loss, losses["val"])
    save_checkpoint(
        model,
        optimizer,
        MAX_ITERS,
        losses["val"],
        rng_state=final_checkpoint_rng_state,
        best_val_loss=best_val_loss,
    )


# ===========================================================================
# 7. ENTRY POINT
# ===========================================================================

if __name__ == "__main__":
    parser = build_arg_parser()
    args = parser.parse_args()
    config = get_config(args)
    apply_config(config, device=args.device)

    if not os.path.exists(DATA_FILE):
        print(f"ERROR: JSONL training documents not found at '{DATA_FILE}'")
        print("Create one JSONL record per document with stable 'id' and 'text' fields.")
        print()
        print("Example:")
        print("  python -m pip install -r requirements-data.txt")
        print("  python download_data.py")
        raise SystemExit(1)

    print(config)
    train(resume=args.resume)
