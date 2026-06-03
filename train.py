"""
train.py - Training Loop for the GPT Language Model
"""

import os
import math
import time
import argparse
import numpy as np
import torch

from model import GPT, GPTConfig
from tokenizer import BPETokenizer


# ===========================================================================
# 0. HYPERPARAMETERS
# ===========================================================================

DATA_FILE = "data/input.txt"
TOKENIZER_FILE = "tokenizer.json"
TRAIN_BIN = "data/train.bin"
VAL_BIN = "data/val.bin"
VAL_SPLIT = 0.1
CHECKPOINT_PATH = "checkpoint.pt"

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

def prepare_data() -> int:
    os.makedirs("data", exist_ok=True)

    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(f"Dataset not found: {DATA_FILE}")

    if os.path.exists(TOKENIZER_FILE):
        print(f"Loading tokenizer from {TOKENIZER_FILE} ...")
        tok = BPETokenizer.load(TOKENIZER_FILE)
    else:
        print("No tokenizer found - training a new one ...")

        with open(DATA_FILE, "r", encoding="utf-8") as f:
            text = f.read(TOKENIZER_SAMPLE_SIZE)

        print(f"Training tokenizer on sample ({len(text) / 1_000_000:.1f} MB)")

        tok = BPETokenizer()
        tok.train(
            text,
            vocab_size=TOKENIZER_VOCAB_SIZE,
            verbose=False,
        )
        tok.save(TOKENIZER_FILE)

        del text

    vocab_size = len(tok)

    if (
        os.path.exists(TRAIN_BIN)
        and os.path.getsize(TRAIN_BIN) > 0
        and os.path.exists(VAL_BIN)
        and os.path.getsize(VAL_BIN) > 0
    ):
        print("Found valid tokenized files - skipping tokenisation.")
        return vocab_size

    print(f"Tokenising {DATA_FILE} ...")
    print(f"Using first {MAX_DATA_CHARS / 1_000_000:.1f} MB for this CPU test run.")

    chunk_size = 100_000
    all_ids = []
    chunk_num = 0
    total_chars = 0

    with open(DATA_FILE, "r", encoding="utf-8") as f:
        while total_chars < MAX_DATA_CHARS:
            remaining = MAX_DATA_CHARS - total_chars
            text = f.read(min(chunk_size, remaining))

            if not text:
                break

            total_chars += len(text)
            chunk_num += 1
            print(f"Encoding chunk {chunk_num}...")

            ids = tok.encode(text)
            all_ids.extend(ids)

            del text
            del ids

    ids = all_ids
    print(f"  encoded {len(ids):,} tokens")

    if len(ids) <= BLOCK_SIZE + 1:
        raise ValueError(
            f"Dataset too small after tokenisation. "
            f"Need more than {BLOCK_SIZE + 1} tokens, found {len(ids)}."
        )

    split_at = int(len(ids) * (1 - VAL_SPLIT))

    train_ids = np.array(ids[:split_at], dtype=np.uint16)
    val_ids = np.array(ids[split_at:], dtype=np.uint16)

    train_ids.tofile(TRAIN_BIN)
    val_ids.tofile(VAL_BIN)

    print(f"  Train: {len(train_ids):,} tokens -> {TRAIN_BIN}")
    print(f"  Val  : {len(val_ids):,} tokens -> {VAL_BIN}")

    return vocab_size


# ===========================================================================
# 2. BATCH SAMPLER
# ===========================================================================

def get_batch(split: str, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    data = np.memmap(
        TRAIN_BIN if split == "train" else VAL_BIN,
        dtype=np.uint16,
        mode="r",
    )

    if len(data) <= BLOCK_SIZE + 1:
        raise ValueError(
            f"{split} dataset too small. "
            f"Need > {BLOCK_SIZE + 1} tokens, found {len(data)}."
        )

    starts = torch.randint(
        len(data) - BLOCK_SIZE,
        (BATCH_SIZE,),
    )

    x = torch.stack([
        torch.from_numpy(data[i:i + BLOCK_SIZE].astype(np.int64))
        for i in starts
    ])

    y = torch.stack([
        torch.from_numpy(data[i + 1:i + BLOCK_SIZE + 1].astype(np.int64))
        for i in starts
    ])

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

@torch.no_grad()
def estimate_loss(model: GPT, device: str) -> dict[str, float]:
    model.eval()
    out = {}

    for split in ("train", "val"):
        losses = torch.zeros(EVAL_ITERS)

        for k in range(EVAL_ITERS):
            x, y = get_batch(split, device)
            _, loss = model(x, targets=y)
            losses[k] = loss.item()

        out[split] = losses.mean().item()

    model.train()
    return out


# ===========================================================================
# 5. CHECKPOINTS
# ===========================================================================

def save_checkpoint(
    model: GPT,
    optimizer: torch.optim.AdamW,
    step: int,
    val_loss: float,
) -> None:
    torch.save({
        "step": step,
        "val_loss": val_loss,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": model.config,
    }, CHECKPOINT_PATH)

    print(
        f"  [checkpoint saved -> {CHECKPOINT_PATH} "
        f"step={step} val_loss={val_loss:.4f}]"
    )


def load_checkpoint(
    model: GPT,
    optimizer: torch.optim.AdamW,
    device: str,
) -> tuple[int, float]:
    ckpt = torch.load(CHECKPOINT_PATH, map_location=device)

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])

    print(
        f"Resumed from {CHECKPOINT_PATH} "
        f"(step={ckpt['step']}, val_loss={ckpt['val_loss']:.4f})"
    )

    return ckpt["step"], ckpt["val_loss"]


# ===========================================================================
# 6. TRAINING LOOP
# ===========================================================================

def train(resume: bool = False) -> None:
    print(f"Device: {DEVICE}")
    torch.manual_seed(1337)

    vocab_size = prepare_data()
    print(f"Vocabulary size: {vocab_size}")

    config = GPTConfig(
        vocab_size=vocab_size,
        block_size=BLOCK_SIZE,
        n_layer=N_LAYER,
        n_head=N_HEAD,
        n_embd=N_EMBD,
        dropout=DROPOUT,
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

    print(f"\nStarting training for {MAX_ITERS} steps ...\n")
    t0 = time.time()

    for step in range(start_step, MAX_ITERS):
        lr = get_lr(step)

        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        if step % EVAL_INTERVAL == 0:
            losses = estimate_loss(model, DEVICE)
            elapsed = time.time() - t0

            print(
                f"step {step:5d}/{MAX_ITERS} | "
                f"train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | "
                f"lr {lr:.2e} | "
                f"time {elapsed:.1f}s"
            )

            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(model, optimizer, step, best_val_loss)

        elif step > 0 and step % SAVE_INTERVAL == 0:
            losses = estimate_loss(model, DEVICE)
            save_checkpoint(model, optimizer, step, losses["val"])

        x, y = get_batch("train", DEVICE)
        _, loss = model(x, targets=y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if GRAD_CLIP > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)

        optimizer.step()

        if step % LOG_INTERVAL == 0:
            t1 = time.time()
            dt = max(t1 - t0, 1e-9)
            t0 = t1

            tokens_per_sec = (BATCH_SIZE * BLOCK_SIZE * LOG_INTERVAL) / dt

            print(
                f"  step {step:5d} | loss {loss.item():.4f} | "
                f"lr {lr:.2e} | {tokens_per_sec:,.0f} tok/s"
            )

    losses = estimate_loss(model, DEVICE)

    print("\nTraining complete.")
    print(
        f"Final train loss: {losses['train']:.4f} | "
        f"Final val loss: {losses['val']:.4f}"
    )

    save_checkpoint(model, optimizer, MAX_ITERS, losses["val"])


# ===========================================================================
# 7. ENTRY POINT
# ===========================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the GPT language model")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from checkpoint.pt if it exists",
    )
    args = parser.parse_args()

    if not os.path.exists(DATA_FILE):
        print(f"ERROR: Training data not found at '{DATA_FILE}'")
        print("Create the file with some text and re-run.")
        print()
        print("Example:")
        print("  mkdir data")
        print("  python -c \"import urllib.request; urllib.request.urlretrieve('https://www.gutenberg.org/cache/epub/100/pg100.txt', 'data/input.txt')\"")
        raise SystemExit(1)

    train(resume=args.resume)
