"""
config.py  —  Centralised Configuration for the LLM Project
=============================================================
What this file does:
  - Defines ALL hyperparameters for every part of the project in one place.
  - Provides several ready-to-use preset configs (nano → large).
  - Lets you override any setting from the command line.
  - Prints a full summary of the active config so you always know
    exactly what settings a run used.

Why have a config file?
  Without it, hyperparameters are scattered across train.py, model.py,
  and generate.py.  Changing the model size means editing 3 files.
  With config.py, you change ONE thing and everything else picks it up.

How to use it in your other files:
    from config import get_config

    cfg = get_config()           # loads defaults + any CLI overrides
    print(cfg)                   # shows every setting

    # Use individual values:
    model = GPT(cfg.model)       # GPTConfig lives inside cfg.model
    lr    = cfg.train.lr         # training settings in cfg.train
    path  = cfg.paths.checkpoint # file paths in cfg.paths

Preset sizes (pass --preset when running train.py):
    nano    →  ~0.4M  params  (for smoke tests and CPU experiments)
    small   →  ~10M   params  (good for experimenting on a GPU)
    medium  →  ~85M   params  (GPT-2 small equivalent)
    large   →  ~350M  params  (GPT-2 medium equivalent, needs a good GPU)
"""

import os
import sys
import json
import argparse
import math
from dataclasses import dataclass, field, asdict
from numbers import Integral, Real
from pathlib import Path
from typing import Optional


# ===========================================================================
# SUB-CONFIGS  —  grouped by concern
# ===========================================================================

@dataclass
class ModelConfig:
    """
    Architecture hyperparameters.
    These define the SIZE and SHAPE of the transformer.

    Changing any of these changes the model architecture, so you cannot
    load a checkpoint trained with different values.
    """
    vocab_size  : int   = 2000   # must match your tokenizer's vocab_size
    block_size  : int   = 512    # context window (max tokens seen at once)
    n_layer     : int   = 4      # number of stacked transformer blocks
    n_head      : int   = 4      # attention heads per block
    n_embd      : int   = 128    # embedding dimension (must be divisible by n_head)
    dropout     : float = 0.1    # dropout probability (0.0 = disabled)
    bias        : bool  = True   # use bias in Linear + LayerNorm layers


@dataclass
class TrainConfig:
    """
    Training loop hyperparameters.
    These control HOW the model learns, not what shape it is.
    You can safely change these between runs without invalidating checkpoints.
    """
    # ── Batching ──────────────────────────────────────────────────────
    batch_size    : int   = 16       # sequences per gradient update
    max_iters     : int   = 50000    # total training steps

    # ── Optimiser (AdamW) ─────────────────────────────────────────────
    lr            : float = 3e-4    # peak learning rate
    weight_decay  : float = 0.1     # L2 regularisation on weight matrices
    beta1         : float = 0.9     # AdamW first moment (momentum)
    beta2         : float = 0.95    # AdamW second moment (RMS)
    grad_clip     : float = 1.0     # gradient norm clipping (0 = disabled)

    # ── Learning rate schedule ────────────────────────────────────────
    warmup_iters  : int   = 100     # steps to linearly ramp LR from 0 → lr
    lr_decay_iters: int   = 50000   # steps over which cosine decay runs
    min_lr        : float = 3e-5    # LR floor (never drops below this)

    # ── Logging and saving ────────────────────────────────────────────
    eval_interval : int   = 500     # evaluate on val set every N steps
    save_interval : int   = 1000    # save checkpoint every N steps
    eval_iters    : int   = 5       # batches to average for val loss estimate
    log_interval  : int   = 10      # print training loss every N steps

    # ── Data split ────────────────────────────────────────────────────
    val_split     : float = 0.1     # fraction of data held out for validation

    # ── Reproducibility ───────────────────────────────────────────────
    seed          : int   = 1337    # random seed (set to 0 to disable)


@dataclass
class GenerateConfig:
    """
    Inference / generation hyperparameters.
    These only affect generate.py, not training at all.
    """
    max_new_tokens : int   = 200    # how many tokens to generate per prompt
    temperature    : float = 1.0    # <1=focused, >1=creative (1.0=neutral)
    top_k          : int   = 50     # only sample from top-K most likely tokens
    stream         : bool  = True   # print tokens one-by-one as they're generated


@dataclass
class PathConfig:
    """
    All file paths used by the project.
    Change these if you want to store files in different locations.
    """
    data_dir       : str = "data"              # folder for raw + tokenized data
    raw_text       : str = "data/input.jsonl"  # one complete document per JSONL record
    train_bin      : str = "data/train.bin"    # tokenized training documents
    val_bin        : str = "data/val.bin"      # tokenized validation documents
    test_bin       : str = "data/test.bin"     # independent held-out test documents
    tokenizer      : str = "tokenizer.json"    # saved tokenizer vocabulary
    checkpoint     : str = "checkpoint.pt"     # saved model weights
    log_file       : str = "train_log.txt"     # optional training log (can be "")


# ===========================================================================
# MASTER CONFIG  —  holds all sub-configs together
# ===========================================================================

@dataclass
class Config:
    """
    The single object you pass around everywhere in the project.

    Usage:
        from config import get_config
        cfg = get_config()

        cfg.model.n_layer     # → 6
        cfg.train.lr          # → 0.0003
        cfg.paths.checkpoint  # → "checkpoint.pt"
        cfg.generate.temp     # → 1.0
    """
    model    : ModelConfig    = field(default_factory=ModelConfig)
    train    : TrainConfig    = field(default_factory=TrainConfig)
    generate : GenerateConfig = field(default_factory=GenerateConfig)
    paths    : PathConfig     = field(default_factory=PathConfig)
    preset   : str            = "custom"   # which preset was used (if any)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """
        Check that the config values are internally consistent.
        Raises ValueError with a helpful message if something is wrong.
        """
        m = self.model
        t = self.train

        integer_values = {
            "vocab_size": m.vocab_size,
            "block_size": m.block_size,
            "n_layer": m.n_layer,
            "n_head": m.n_head,
            "n_embd": m.n_embd,
            "batch_size": t.batch_size,
            "max_iters": t.max_iters,
            "warmup_iters": t.warmup_iters,
            "lr_decay_iters": t.lr_decay_iters,
            "eval_interval": t.eval_interval,
            "save_interval": t.save_interval,
            "eval_iters": t.eval_iters,
            "log_interval": t.log_interval,
            "seed": t.seed,
            "max_new_tokens": self.generate.max_new_tokens,
            "top_k": self.generate.top_k,
        }
        for name, value in integer_values.items():
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must be an integer")

        real_values = {
            "dropout": m.dropout,
            "learning rate": t.lr,
            "minimum learning rate": t.min_lr,
            "weight decay": t.weight_decay,
            "gradient clipping norm": t.grad_clip,
            "AdamW beta1": t.beta1,
            "AdamW beta2": t.beta2,
            "validation split": t.val_split,
            "generation temperature": self.generate.temperature,
        }
        for name, value in real_values.items():
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be numeric")

        if not isinstance(m.bias, bool):
            raise ValueError("bias must be a boolean")
        if not isinstance(self.generate.stream, bool):
            raise ValueError("stream must be a boolean")
        path_fields = (
            "data_dir",
            "raw_text",
            "train_bin",
            "val_bin",
            "test_bin",
            "tokenizer",
            "checkpoint",
            "log_file",
        )
        for name in path_fields:
            value = getattr(self.paths, name)
            if not isinstance(value, str):
                raise ValueError(f"{name} path must be a string")
            if name != "log_file" and not value.strip():
                raise ValueError(f"{name} path must not be blank")

        # These paths are read from or written by the pretraining pipeline.
        # Reject aliases (including existing symlinks and Windows case
        # differences) before tokenization can overwrite a source artifact.
        file_paths = {
            "raw_text": self.paths.raw_text,
            "tokenizer": self.paths.tokenizer,
            "train_bin": self.paths.train_bin,
            "val_bin": self.paths.val_bin,
            "test_bin": self.paths.test_bin,
            "checkpoint": self.paths.checkpoint,
        }
        resolved_paths: dict[str, str] = {}
        for name, value in file_paths.items():
            try:
                resolved_paths[name] = os.path.normcase(
                    str(Path(value).expanduser().resolve())
                )
            except (OSError, RuntimeError) as exc:
                raise ValueError(f"{name} path cannot be resolved: {exc}") from exc

        names = list(resolved_paths)
        for index, name in enumerate(names):
            for other_name in names[index + 1:]:
                if resolved_paths[name] == resolved_paths[other_name]:
                    raise ValueError(
                        f"{name} and {other_name} paths must not refer to the same file"
                    )

        data_dir_path = Path(
            os.path.normcase(
                str(Path(self.paths.data_dir).expanduser().resolve())
            )
        )
        existing_ancestor = data_dir_path
        while not existing_ancestor.exists() and existing_ancestor != existing_ancestor.parent:
            existing_ancestor = existing_ancestor.parent
        if existing_ancestor.exists() and not existing_ancestor.is_dir():
            raise ValueError(
                "data_dir path must not be an existing file or be nested beneath a file"
            )

        manifest_path = os.path.normcase(
            str((Path(self.paths.data_dir).expanduser() / "pretraining_manifest.json").resolve())
        )
        if resolved_paths["raw_text"] == manifest_path:
            raise ValueError("raw_text path must not overwrite the pretraining manifest")

        all_paths = {
            **resolved_paths,
            "manifest": manifest_path,
        }
        staging_paths = {
            "token_cache_staging": os.path.normcase(
                str(Path(f"{self.paths.train_bin}.all.tmp").expanduser().resolve())
            ),
            "train_cache_staging": os.path.normcase(
                str(Path(f"{self.paths.train_bin}.tmp").expanduser().resolve())
            ),
            "val_cache_staging": os.path.normcase(
                str(Path(f"{self.paths.val_bin}.tmp").expanduser().resolve())
            ),
            "test_cache_staging": os.path.normcase(
                str(Path(f"{self.paths.test_bin}.tmp").expanduser().resolve())
            ),
            "manifest_staging": os.path.normcase(
                str((Path(self.paths.data_dir).expanduser() / "pretraining_manifest.json.tmp").resolve())
            ),
        }
        all_paths.update(staging_paths)

        for name, resolved_path in all_paths.items():
            file_path = Path(resolved_path)
            if data_dir_path == file_path or file_path in data_dir_path.parents:
                raise ValueError(
                    f"data_dir path must not equal or be nested beneath the {name} path"
                )

        names = list(all_paths)
        for index, name in enumerate(names):
            for other_name in names[index + 1:]:
                if all_paths[name] == all_paths[other_name]:
                    raise ValueError(
                        f"{name} and {other_name} paths must not refer to the same file"
                    )

        if not isinstance(self.preset, str):
            raise ValueError("preset must be a string")

        if m.n_head < 1 or m.n_layer < 1 or m.n_embd < 1:
            raise ValueError("n_layer, n_head, and n_embd must be positive")

        if m.n_embd % m.n_head != 0:
            raise ValueError(
                f"n_embd ({m.n_embd}) must be divisible by n_head ({m.n_head}). "
                f"Try n_embd={m.n_head * (m.n_embd // m.n_head)} or "
                f"n_head={m.n_embd // (m.n_embd // m.n_head)}."
            )

        if not 256 < m.vocab_size <= 65_535:
            raise ValueError(
                f"vocab_size ({m.vocab_size}) must be between 257 and 65,535 "
                "so the reserved EOS token also fits in unsigned 16-bit IDs."
            )

        if m.block_size < 8:
            raise ValueError(f"block_size ({m.block_size}) is too small. Use at least 8.")
        if not 0.0 <= m.dropout < 1.0:
            raise ValueError("dropout must be in the interval [0, 1)")
        if t.batch_size < 1 or t.max_iters < 1:
            raise ValueError("batch_size and max_iters must be positive")
        finite_values = {
            "learning rate": t.lr,
            "minimum learning rate": t.min_lr,
            "weight decay": t.weight_decay,
            "gradient clipping norm": t.grad_clip,
            "AdamW beta1": t.beta1,
            "AdamW beta2": t.beta2,
            "generation temperature": self.generate.temperature,
        }
        for name, value in finite_values.items():
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if t.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative")
        if t.grad_clip < 0:
            raise ValueError("grad_clip cannot be negative; use 0 to disable clipping")
        if not 0.0 <= t.beta1 < 1.0 or not 0.0 <= t.beta2 < 1.0:
            raise ValueError("AdamW beta1 and beta2 must be in [0, 1)")
        if t.warmup_iters < 0 or t.lr_decay_iters < 1:
            raise ValueError("warmup_iters must be non-negative and lr_decay_iters positive")
        if t.eval_interval < 1 or t.save_interval < 1 or t.eval_iters < 1 or t.log_interval < 1:
            raise ValueError("evaluation, save, and logging intervals must be positive")

        if t.lr <= 0 or t.min_lr < 0 or t.min_lr >= t.lr:
            raise ValueError(
                f"learning rates must satisfy 0 <= min_lr ({t.min_lr}) < "
                f"lr ({t.lr})."
            )

        if t.warmup_iters >= t.max_iters:
            raise ValueError(
                f"warmup_iters ({t.warmup_iters}) must be less than "
                f"max_iters ({t.max_iters})."
            )
        if t.lr_decay_iters <= t.warmup_iters:
            raise ValueError(
                "lr_decay_iters must be greater than warmup_iters so the "
                "cosine schedule has a valid decay interval."
            )

        if not (0.0 < t.val_split < 1.0):
            raise ValueError(f"val_split ({t.val_split}) must be between 0 and 1.")

        if t.seed < 0:
            raise ValueError("seed must be non-negative; use 0 to disable")

        if self.generate.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.generate.top_k < 0:
            raise ValueError("top_k must be zero (disabled) or positive")
        if self.generate.temperature < 0:
            raise ValueError(
                f"temperature ({self.generate.temperature}) cannot be negative; "
                "use 0 for greedy decoding or a positive value for sampling."
            )

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Convert the entire config to a plain Python dictionary."""
        return {
            "preset"   : self.preset,
            "model"    : asdict(self.model),
            "train"    : asdict(self.train),
            "generate" : asdict(self.generate),
            "paths"    : asdict(self.paths),
        }

    def save(self, path: str) -> None:
        """Save the config to a JSON file (useful for logging experiment settings)."""
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Config saved to {path}")

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        """Reconstruct and validate a Config from a plain dictionary."""
        if not isinstance(d, dict):
            raise ValueError("Configuration document must be a JSON object")

        try:
            cfg = cls(
                preset=d.get("preset", "custom"),
                model=ModelConfig(**d["model"]),
                train=TrainConfig(**d["train"]),
                generate=GenerateConfig(**d["generate"]),
                paths=PathConfig(**d["paths"]),
            )
            cfg.validate()
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid configuration document: {exc}") from exc
        return cfg

    @classmethod
    def load(cls, path: str) -> "Config":
        """Load a config from a JSON file."""
        with open(path) as f:
            d = json.load(f)
        cfg = cls.from_dict(d)
        print(f"Config loaded from {path}  (preset={cfg.preset})")
        return cfg

    # ------------------------------------------------------------------
    # Pretty print
    # ------------------------------------------------------------------

    def __str__(self) -> str:
        """
        Human-readable summary of all settings.
        Printed at the start of every training run so you have a record.
        """
        lines = [
            "",
            "╔══════════════════════════════════════════════════════╗",
            f"║  Config  (preset: {self.preset:<34}║",
            "╠══════════════════════════════════════════════════════╣",
            "║  MODEL                                               ║",
            f"║    vocab_size  : {self.model.vocab_size:<35}║",
            f"║    block_size  : {self.model.block_size:<35}║",
            f"║    n_layer     : {self.model.n_layer:<35}║",
            f"║    n_head      : {self.model.n_head:<35}║",
            f"║    n_embd      : {self.model.n_embd:<35}║",
            f"║    dropout     : {self.model.dropout:<35}║",
            f"║    bias        : {str(self.model.bias):<35}║",
            "╠══════════════════════════════════════════════════════╣",
            "║  TRAINING                                            ║",
            f"║    batch_size  : {self.train.batch_size:<35}║",
            f"║    max_iters   : {self.train.max_iters:<35}║",
            f"║    lr          : {self.train.lr:<35}║",
            f"║    weight_decay: {self.train.weight_decay:<35}║",
            f"║    grad_clip   : {self.train.grad_clip:<35}║",
            f"║    warmup_iters: {self.train.warmup_iters:<35}║",
            f"║    val_split   : {self.train.val_split:<35}║",
            "╠══════════════════════════════════════════════════════╣",
            "║  GENERATION                                          ║",
            f"║    max_tokens  : {self.generate.max_new_tokens:<35}║",
            f"║    temperature : {self.generate.temperature:<35}║",
            f"║    top_k       : {self.generate.top_k:<35}║",
            "╠══════════════════════════════════════════════════════╣",
            "║  PATHS                                               ║",
            f"║    raw_text    : {self.paths.raw_text:<35}║",
            f"║    checkpoint  : {self.paths.checkpoint:<35}║",
            f"║    tokenizer   : {self.paths.tokenizer:<35}║",
            "╚══════════════════════════════════════════════════════╝",
            "",
        ]
        return "\n".join(lines)


# ===========================================================================
# PRESET CONFIGURATIONS
# Named sizes so you don't have to look up "what n_embd should I use?"
# ===========================================================================

PRESETS: dict[str, dict] = {

    # ── nano ─────────────────────────────────────────────────────────
    # ~200K parameters.  Trains in minutes on a laptop CPU.
    # Good for: verifying your code works end-to-end before scaling up.
    "nano": dict(
        n_layer=2, n_head=2, n_embd=64,
        block_size=128, batch_size=8, max_iters=2000,
        lr=3e-4, warmup_iters=50, lr_decay_iters=2000,
    ),

    # ── small ────────────────────────────────────────────────────────
    # ~10M parameters.  Trains in hours on a single GPU.
    # Good for: first real experiments, Shakespeare-scale datasets.
    "small": dict(
        n_layer=6, n_head=6, n_embd=384,
        block_size=512, batch_size=16, max_iters=5000,
        lr=3e-4, warmup_iters=100, lr_decay_iters=5000,
    ),

    # ── medium ───────────────────────────────────────────────────────
    # ~85M parameters.  GPT-2 small equivalent.
    # Trains in days on a consumer GPU (RTX 3090 etc.).
    "medium": dict(
        n_layer=12, n_head=12, n_embd=768,
        block_size=1024, batch_size=64, max_iters=100_000,
        lr=3e-4, warmup_iters=2000, lr_decay_iters=100_000,
        min_lr=3e-5,
    ),

    # ── large ────────────────────────────────────────────────────────
    # ~350M parameters.  GPT-2 medium equivalent.
    # Needs multiple GPUs or a cloud instance for practical training.
    "large": dict(
        n_layer=24, n_head=16, n_embd=1024,
        block_size=1024, batch_size=128, max_iters=300_000,
        lr=2e-4, warmup_iters=5000, lr_decay_iters=300_000,
        min_lr=2e-5,
    ),
}


def apply_preset(cfg: Config, preset_name: str) -> Config:
    """
    Apply a named preset to a Config object.
    Only overrides the fields listed in the preset dict —
    everything else stays at its default value.

    Args:
        cfg         : Config object to modify
        preset_name : one of "nano", "small", "medium", "large"

    Returns:
        the same Config object, modified in place
    """
    if preset_name not in PRESETS:
        raise ValueError(
            f"Unknown preset '{preset_name}'. "
            f"Choose from: {list(PRESETS.keys())}"
        )

    p = PRESETS[preset_name]

    # Apply model-related preset values
    for key in ("n_layer", "n_head", "n_embd", "block_size"):
        if key in p:
            setattr(cfg.model, key, p[key])

    # Apply training-related preset values
    for key in ("batch_size", "max_iters", "lr", "warmup_iters",
                "lr_decay_iters", "min_lr"):
        if key in p:
            setattr(cfg.train, key, p[key])

    cfg.preset = preset_name
    return cfg


# ===========================================================================
# CLI ARGUMENT PARSER
# Lets you override any config value from the command line.
# ===========================================================================

def build_arg_parser() -> argparse.ArgumentParser:
    """
    Build an ArgumentParser that exposes every config field as a CLI flag.

    Examples:
        python train.py --preset small
        python train.py --preset nano --n_layer 8 --lr 1e-3
        python train.py --batch_size 64 --max_iters 10000
    """
    p = argparse.ArgumentParser(
        description="Train a GPT language model from scratch",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Preset ────────────────────────────────────────────────────────
    p.add_argument("--preset",   type=str, default=None,
                   choices=list(PRESETS.keys()),
                   help="Named model size preset (overrides individual model flags)")

    # ── Resume ────────────────────────────────────────────────────────
    p.add_argument("--resume",   action="store_true",
                   help="Resume training from an existing checkpoint")

    # ── Model ─────────────────────────────────────────────────────────
    p.add_argument("--vocab_size",  type=int,   help="Vocabulary size")
    p.add_argument("--block_size",  type=int,   help="Context window length")
    p.add_argument("--n_layer",     type=int,   help="Number of transformer blocks")
    p.add_argument("--n_head",      type=int,   help="Number of attention heads")
    p.add_argument("--n_embd",      type=int,   help="Embedding dimension")
    p.add_argument("--dropout",     type=float, help="Dropout probability")
    p.add_argument("--no_bias",     action="store_true",
                   help="Disable bias in Linear and LayerNorm layers")

    # ── Training ──────────────────────────────────────────────────────
    p.add_argument("--batch_size",    type=int,   help="Batch size")
    p.add_argument("--max_iters",     type=int,   help="Total training steps")
    p.add_argument("--lr",            type=float, help="Peak learning rate")
    p.add_argument("--weight_decay",  type=float, help="Weight decay")
    p.add_argument("--grad_clip",     type=float, help="Gradient clipping norm")
    p.add_argument("--warmup_iters",  type=int,   help="LR warmup steps")
    p.add_argument("--lr_decay_iters",type=int,   help="Cosine decay steps")
    p.add_argument("--min_lr",         type=float, help="Minimum learning rate")
    p.add_argument("--beta1",          type=float, help="AdamW beta1")
    p.add_argument("--beta2",          type=float, help="AdamW beta2")
    p.add_argument("--eval_interval", type=int,   help="Validation interval")
    p.add_argument("--save_interval", type=int,   help="Checkpoint interval")
    p.add_argument("--eval_iters",    type=int,   help="Validation batches")
    p.add_argument("--log_interval",  type=int,   help="Logging interval")
    p.add_argument("--val_split",     type=float, help="Validation data fraction")
    p.add_argument("--seed",          type=int,   help="Random seed")
    p.add_argument("--device",        type=str,   help="Training device: cpu, cuda, or mps")

    # ── Generation ────────────────────────────────────────────────────
    p.add_argument("--max_new_tokens", type=int,   help="Tokens to generate")
    p.add_argument("--temperature",    type=float, help="Sampling temperature")
    p.add_argument("--top_k",          type=int,   help="Top-k sampling")

    # ── Paths ─────────────────────────────────────────────────────────
    p.add_argument("--data_dir",    type=str, help="Data directory")
    p.add_argument("--checkpoint",  type=str, help="Checkpoint file path")
    p.add_argument("--tokenizer",   type=str, help="Tokenizer JSON file path")

    return p


def get_config(args: Optional[argparse.Namespace] = None) -> Config:
    """
    Build the final Config object.

    Priority (highest → lowest):
        1. CLI arguments   (--n_layer 8)
        2. Preset values   (--preset small)
        3. Default values  (defined in the dataclasses above)

    This is the function used by the pretraining entry point in train.py.

    Args:
        args : parsed argparse.Namespace, or None to parse sys.argv automatically

    Returns:
        a validated Config object
    """
    if args is None:
        parser = build_arg_parser()
        args   = parser.parse_args()

    cfg = Config()

    # Step 1: Apply preset (if given) — overrides defaults
    if hasattr(args, "preset") and args.preset:
        apply_preset(cfg, args.preset)

    # Step 2: Apply individual CLI flags — overrides preset
    # Model
    if args.vocab_size  is not None: cfg.model.vocab_size  = args.vocab_size
    if args.block_size  is not None: cfg.model.block_size  = args.block_size
    if args.n_layer     is not None: cfg.model.n_layer     = args.n_layer
    if args.n_head      is not None: cfg.model.n_head      = args.n_head
    if args.n_embd      is not None: cfg.model.n_embd      = args.n_embd
    if args.dropout     is not None: cfg.model.dropout     = args.dropout
    if getattr(args, "no_bias", False):  cfg.model.bias    = False

    # Training
    if args.batch_size   is not None: cfg.train.batch_size   = args.batch_size
    if args.max_iters    is not None: cfg.train.max_iters    = args.max_iters
    if args.max_iters is not None and args.lr_decay_iters is None:
        cfg.train.lr_decay_iters = cfg.train.max_iters
    if args.lr           is not None: cfg.train.lr           = args.lr
    if args.weight_decay is not None: cfg.train.weight_decay = args.weight_decay
    if args.grad_clip    is not None: cfg.train.grad_clip    = args.grad_clip
    if args.warmup_iters is not None: cfg.train.warmup_iters = args.warmup_iters
    if args.lr_decay_iters is not None: cfg.train.lr_decay_iters = args.lr_decay_iters
    if args.min_lr is not None: cfg.train.min_lr = args.min_lr
    if args.beta1 is not None: cfg.train.beta1 = args.beta1
    if args.beta2 is not None: cfg.train.beta2 = args.beta2
    if args.eval_interval is not None: cfg.train.eval_interval = args.eval_interval
    if args.save_interval is not None: cfg.train.save_interval = args.save_interval
    if args.eval_iters is not None: cfg.train.eval_iters = args.eval_iters
    if args.log_interval is not None: cfg.train.log_interval = args.log_interval
    if args.val_split    is not None: cfg.train.val_split    = args.val_split
    if args.seed         is not None: cfg.train.seed         = args.seed

    # Generation
    if args.max_new_tokens is not None: cfg.generate.max_new_tokens = args.max_new_tokens
    if args.temperature    is not None: cfg.generate.temperature    = args.temperature
    if args.top_k          is not None: cfg.generate.top_k          = args.top_k

    # Paths
    if args.data_dir   is not None:
        cfg.paths.data_dir   = args.data_dir
        cfg.paths.raw_text   = os.path.join(args.data_dir, "input.jsonl")
        cfg.paths.train_bin  = os.path.join(args.data_dir, "train.bin")
        cfg.paths.val_bin    = os.path.join(args.data_dir, "val.bin")
        cfg.paths.test_bin   = os.path.join(args.data_dir, "test.bin")
    if args.checkpoint is not None: cfg.paths.checkpoint = args.checkpoint
    if args.tokenizer  is not None: cfg.paths.tokenizer  = args.tokenizer

    # Step 3: Validate — catch mistakes early
    cfg.validate()

    return cfg


# ===========================================================================
# QUICK DEMO  —  python config.py
# ===========================================================================

if __name__ == "__main__":
    print("Default config:")
    print(Config())

    print("\nNano preset:")
    nano = Config()
    apply_preset(nano, "nano")
    print(nano)

    print("\nSmall preset:")
    small = Config()
    apply_preset(small, "small")
    print(small)

    # Save and reload
    small.save("config_small.json")
    reloaded = Config.load("config_small.json")
    print(f"\nReloaded preset: {reloaded.preset}")
    print(f"n_embd matches: {reloaded.model.n_embd == small.model.n_embd}")

    # Validate catches mistakes
    print("\nTesting validation ...")
    try:
        bad = Config()
        bad.model.n_embd = 100   # not divisible by n_head=6
        bad.validate()
    except ValueError as e:
        print(f"  Caught error (expected): {e}")

    print("\nAll checks passed.")