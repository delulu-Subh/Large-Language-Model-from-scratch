"""
generate.py  —  Text Generation (Inference) for the GPT Language Model
=======================================================================
What this file does:
  1. Loads a trained model from the bundled checkpoint_50mb.pt
  2. Loads the tokenizer from tokenizer.json
  3. Takes a text prompt from you
  4. Generates new text token-by-token using the model
  5. Prints the result to the terminal

How to run:
    # Interactive mode (type prompts one at a time):
    python generate.py

    # One-shot prompt from the command line:
    python generate.py --prompt "Once upon a time" --tokens 200

    # More creative output (higher temperature):
    python generate.py --prompt "The sky was" --temp 1.2

    # More focused output (lower temperature):
    python generate.py --prompt "The sky was" --temp 0.7 --top_k 20

What "generating" means, in plain English:
    The model sees your prompt and predicts: "what token is most likely
    to come next?"  It samples one token, appends it, then repeats —
    each new token sees the full history so far.  This is called
    auto-regressive generation.
"""

import os
import argparse
import codecs
import math
import torch

from model import GPT
from tokenizer import BPETokenizer
from checkpoint_utils import (
    load_model_checkpoint,
    validate_tokenizer_checkpoint,
)


# ===========================================================================
# DEFAULT SETTINGS  —  change these or override via command-line flags
# ===========================================================================

CHECKPOINT_PATH = "checkpoint_50mb.pt"    # bundled trained model weights
TOKENIZER_FILE  = "tokenizer.json"   # saved tokenizer vocabulary
MAX_NEW_TOKENS  = 200                # how many tokens to generate
TEMPERATURE     = 1.0                # creativity knob (see below)
TOP_K           = 50                 # only sample from top-K most likely tokens
DEVICE = "cuda" if torch.cuda.is_available() else \
         "mps"  if torch.backends.mps.is_available() else "cpu"


def _tokenizer_vocab_size(tokenizer: BPETokenizer) -> int:
    """Return vocabulary size for project tokenizers and lightweight test adapters."""
    try:
        return len(tokenizer)
    except TypeError:
        vocab = getattr(tokenizer, "vocab", None)
        if not isinstance(vocab, dict):
            raise TypeError("tokenizer must expose __len__() or a vocab mapping")
        return len(vocab)


def _validate_generation_settings(
    max_tokens: int,
    temperature: float,
    top_k: int | None,
    vocab_size: int | None = None,
) -> None:
    """Reject invalid sampling settings before model inference starts."""
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError("max_tokens must be a positive integer")
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and non-negative")
    if top_k is not None and (
        isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0
    ):
        raise ValueError("top_k must be zero (disabled) or a positive integer")
    if (
        vocab_size is not None
        and top_k not in (None, 0)
        and top_k > vocab_size
    ):
        raise ValueError("top_k cannot exceed the tokenizer vocabulary size")


# ===========================================================================
# 1.  LOAD MODEL FROM CHECKPOINT
# ===========================================================================

def load_model(checkpoint_path: str, device: str) -> GPT:
    """Load a trusted MiniGPT checkpoint with restricted deserialization."""
    print(f"Loading checkpoint from {checkpoint_path} ...")
    model, checkpoint = load_model_checkpoint(checkpoint_path, device)
    step = checkpoint.get("step", "?")
    val_loss = checkpoint.get("val_loss", "?")
    print(f"  Loaded model (trained for {step} steps, val_loss={val_loss})")
    print(f"  Parameters: {model.num_parameters():,}")
    return model

# ===========================================================================
# 2.  LOAD TOKENIZER
# ===========================================================================

def load_tokenizer(tokenizer_path: str) -> BPETokenizer:
    """
    Load the BPE tokenizer vocabulary from a JSON file.

    Args:
        tokenizer_path : path to tokenizer.json (saved by tokenizer.py)

    Returns:
        BPETokenizer ready to encode/decode
    """
    tok = BPETokenizer.load(tokenizer_path)
    return tok



def load_model_and_tokenizer(
    checkpoint_path: str,
    tokenizer_path: str,
    device: str,
) -> tuple[GPT, BPETokenizer, bool]:
    """Load a matched local artifact pair and verify its tokenizer fingerprint."""
    print(f"Loading checkpoint from {checkpoint_path} ...")
    model, checkpoint = load_model_checkpoint(checkpoint_path, device)
    print(
        f"  Loaded model (trained for {checkpoint.get('step', '?')} steps, "
        f"val_loss={checkpoint.get('val_loss', '?')})"
    )
    print(f"  Parameters: {model.num_parameters():,}")
    tokenizer = load_tokenizer(tokenizer_path)
    fingerprint_verified = validate_tokenizer_checkpoint(
        tokenizer_path, checkpoint
    )
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary ({len(tokenizer)}) does not match model "
            f"vocabulary ({model.config.vocab_size})"
        )
    return model, tokenizer, fingerprint_verified


# ===========================================================================
# 3.  ENCODE PROMPT
# ===========================================================================

def encode_prompt(prompt: str, tokenizer: BPETokenizer, device: str) -> torch.Tensor:
    """
    Convert a text prompt into a tensor of token IDs ready for the model.

    Args:
        prompt    : the text string to start generation from
        tokenizer : our BPETokenizer
        device    : torch device string

    Returns:
        tensor of shape (1, T)  — batch size 1, T = number of prompt tokens

    Example:
        prompt = "Hello world"
        ids    = [72, 101, 108, ...]    ← token IDs from the tokenizer
        tensor = shape (1, len(ids))
    """
    ids = tokenizer.encode(prompt)

    if len(ids) == 0:
        # Empty prompt: start from token 0 (a neutral starting point)
        print("  (empty prompt — starting from token 0)")
        ids = [0]

    # torch.long = int64, which is what the model's embedding layer expects
    tensor = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    # unsqueeze(0) adds the batch dimension: (T,) → (1, T)
    return tensor


# ===========================================================================
# 4.  GENERATE TEXT
# ===========================================================================

def generate_text(
    model       : GPT,
    tokenizer   : BPETokenizer,
    prompt      : str,
    max_tokens  : int   = MAX_NEW_TOKENS,
    temperature : float = TEMPERATURE,
    top_k       : int   = TOP_K,
) -> tuple[str, str]:
    """
    Generate text given a prompt string.

    This is just a clean wrapper around model.generate() that handles
    the encode → generate → decode pipeline.

    Args:
        model       : trained GPT model (in eval mode)
        tokenizer   : BPETokenizer for encoding/decoding
        prompt      : starting text string
        max_tokens  : how many new tokens to produce
        temperature : controls randomness
                        = 1.0  →  sample from the true distribution
                        < 1.0  →  sharper (less random, more repetitive)
                        > 1.0  →  flatter (more creative, more chaotic)
        top_k       : only consider the top-K most probable next tokens.
                      Filters out very unlikely tokens which can produce
                      nonsense.  Typical values: 20–100.

    Returns:
        The full generated string (prompt + new text)
    """
    device = next(model.parameters()).device

    _validate_generation_settings(
        max_tokens, temperature, top_k, vocab_size=_tokenizer_vocab_size(tokenizer)
    )

    # ── Encode the prompt ─────────────────────────────────────────────
    idx = encode_prompt(prompt, tokenizer, str(device))
    prompt_length = idx.size(1)

    print(f"\n  Prompt tokens : {prompt_length}")
    print(f"  Generating    : {max_tokens} new tokens ...")
    print(f"  Temperature   : {temperature}")
    print(f"  Top-k         : {top_k}")
    print()

    # ── Run the model's generation loop ──────────────────────────────
    # torch.no_grad(): no gradient tracking needed for inference.
    # This makes it ~2x faster and uses much less memory.
    with torch.no_grad():
        idx = model.generate(
            idx,
            max_new_tokens = max_tokens,
            temperature    = temperature,
            top_k          = top_k,
            eos_token_id   = getattr(tokenizer, "eos_token_id", None),
        )

    # ── Decode all token IDs back to a string ─────────────────────────
    all_ids        = idx[0].tolist()   # remove batch dim, convert to Python list
    generated_ids  = all_ids[prompt_length:]   # just the newly generated tokens

    full_text      = tokenizer.decode(all_ids)
    new_text       = tokenizer.decode(generated_ids)

    return full_text, new_text


# ===========================================================================
# 5.  STREAMING GENERATION  (token by token, prints as it goes)
# ===========================================================================

def generate_streaming(
    model       : GPT,
    tokenizer   : BPETokenizer,
    prompt      : str,
    max_tokens  : int   = MAX_NEW_TOKENS,
    temperature : float = TEMPERATURE,
    top_k       : int   = TOP_K,
) -> None:
    """
    Like generate_text() but prints each token as soon as it is produced,
    instead of waiting for the full output.  Feels like ChatGPT streaming.

    This manually re-implements the generation loop from model.py so we
    can decode and print each token individually.

    Args:
        (same as generate_text)
    """
    from torch.nn import functional as F

    _validate_generation_settings(
        max_tokens, temperature, top_k, vocab_size=_tokenizer_vocab_size(tokenizer)
    )
    if model.training:
        raise RuntimeError(
            "Streaming generation requires model.eval() so dropout is disabled."
        )

    device = next(model.parameters()).device
    idx = encode_prompt(prompt, tokenizer, str(device))
    text_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    supports_cache = callable(getattr(model, "forward_cached", None))
    cached_logits = None
    past_key_values = None
    cached_context_length = 0

    # Print the prompt first (so the output looks continuous).
    print(prompt, end="", flush=True)

    with torch.no_grad():
        if supports_cache:
            initial_context = idx[:, -model.config.block_size:]
            cached_logits, past_key_values = model.forward_cached(initial_context)
            cached_context_length = initial_context.size(1)

        for generation_index in range(max_tokens):
            if supports_cache:
                logits = cached_logits[:, -1, :]
            else:
                idx_cond = idx[:, -model.config.block_size:]
                logits, _ = model(idx_cond)
                logits = logits[:, -1, :]

            if temperature == 0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    top_indices = torch.topk(
                        logits, k=top_k, dim=-1
                    ).indices
                    keep = torch.zeros_like(logits, dtype=torch.bool)
                    keep.scatter_(dim=-1, index=top_indices, value=True)
                    logits = logits.masked_fill(~keep, float("-inf"))
                probabilities = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)

            token_id = int(next_token.item())
            if token_id == getattr(tokenizer, "eos_token_id", None):
                break
            token_bytes = tokenizer.vocab[token_id]
            token_str = text_decoder.decode(token_bytes, final=False)
            if token_str:
                print(token_str, end="", flush=True)

            idx = torch.cat((idx, next_token), dim=1)

            if supports_cache and generation_index + 1 < max_tokens:
                if cached_context_length < model.config.block_size:
                    cached_logits, past_key_values = model.forward_cached(
                        next_token,
                        past_key_values,
                    )
                    cached_context_length += 1
                else:
                    sliding_context = idx[:, -model.config.block_size:]
                    cached_logits, past_key_values = model.forward_cached(
                        sliding_context
                    )
                    cached_context_length = sliding_context.size(1)

    final_text = text_decoder.decode(b"", final=True)
    if final_text:
        print(final_text, end="", flush=True)
    print()   # newline at the end


# ===========================================================================
# 6.  INTERACTIVE REPL
#     Lets you type prompts one at a time without reloading the model.
# ===========================================================================

def interactive_loop(
    model       : GPT,
    tokenizer   : BPETokenizer,
    max_tokens  : int,
    temperature : float,
    top_k       : int,
) -> None:
    """
    Read-Eval-Print loop for interactive generation.

    Type a prompt → press Enter → see generated text.
    Type 'quit' or press Ctrl-C to exit.
    Type 'set temp=X' to change temperature on the fly.
    Type 'set tokens=X' to change max_tokens on the fly.
    """
    print("\n" + "=" * 60)
    print("  Interactive generation mode")
    print("  Commands:  set temp=0.8  |  set tokens=300  |  quit")
    print("=" * 60 + "\n")

    while True:
        try:
            prompt = input("Prompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not prompt:
            continue

        if prompt.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        # ── Handle settings commands ──────────────────────────────
        if prompt.startswith("set "):
            parts = prompt[4:].strip().split("=")
            if len(parts) == 2:
                key, val = parts[0].strip(), parts[1].strip()
                try:
                    if key == "temp":
                        temperature = float(val)
                        print(f"  → temperature set to {temperature}")
                    elif key == "tokens":
                        max_tokens = int(val)
                        print(f"  → max_tokens set to {max_tokens}")
                    elif key == "topk":
                        top_k = int(val)
                        print(f"  → top_k set to {top_k}")
                    else:
                        print(f"  Unknown setting '{key}'. Try: temp, tokens, topk")
                except ValueError:
                    print(f"  Invalid value '{val}'")
            continue

        # ── Generate ──────────────────────────────────────────────
        print("\n" + "-" * 60)
        generate_streaming(model, tokenizer, prompt, max_tokens, temperature, top_k)
        print("-" * 60 + "\n")


# ===========================================================================
# 7.  ENTRY POINT
# ===========================================================================

if __name__ == "__main__":

    # ── Parse command-line arguments ──────────────────────────────────
    parser = argparse.ArgumentParser(description="Generate text with the trained GPT model")

    parser.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Text prompt to start generation from. If omitted, enters interactive mode."
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=MAX_NEW_TOKENS,
        help=f"Number of new tokens to generate (default: {MAX_NEW_TOKENS})"
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=TEMPERATURE,
        help=f"Sampling temperature: <1=focused, >1=creative (default: {TEMPERATURE})"
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=TOP_K,
        help=f"Top-k sampling: only sample from top K tokens (default: {TOP_K})"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=CHECKPOINT_PATH,
        help=f"Path to checkpoint file (default: {CHECKPOINT_PATH})"
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=TOKENIZER_FILE,
        help=f"Path to tokenizer JSON file (default: {TOKENIZER_FILE})"
    )
    parser.add_argument(
        "--no_stream",
        action="store_true",
        help="Print full output at once instead of streaming token by token"
    )

    args = parser.parse_args()

    # ── Prerequisite checks ───────────────────────────────────────────
    if not os.path.exists(args.checkpoint):
        print(f"ERROR: Checkpoint not found at '{args.checkpoint}'")
        print("Train the model first:  python train.py")
        raise SystemExit(1)

    if not os.path.exists(args.tokenizer):
        print(f"ERROR: Tokenizer not found at '{args.tokenizer}'")
        print("Train the tokenizer first:  python train.py  (it runs prepare_data automatically)")
        raise SystemExit(1)

    # ── Load model and tokenizer (done once, shared across all prompts) ──
    print(f"Using device: {DEVICE}\n")
    model, tokenizer, fingerprint_verified = load_model_and_tokenizer(
        args.checkpoint, args.tokenizer, DEVICE
    )
    print(
        "Tokenizer fingerprint: "
        + ("verified" if fingerprint_verified else "legacy / unverified")
    )
    if args.tokens < 1:
        raise SystemExit("--tokens must be positive")
    if not math.isfinite(args.temp) or args.temp < 0:
        raise SystemExit("--temp must be finite and non-negative")
    if args.top_k < 0:
        raise SystemExit("--top_k must be zero (disabled) or positive")

    # ── One-shot or interactive ───────────────────────────────────────
    if args.prompt is not None:
        # Single prompt supplied on the command line
        print("\n" + "=" * 60)
        if args.no_stream:
            full_text, new_text = generate_text(
                model, tokenizer, args.prompt,
                args.tokens, args.temp, args.top_k
            )
            print(full_text)
        else:
            generate_streaming(
                model, tokenizer, args.prompt,
                args.tokens, args.temp, args.top_k
            )
        print("=" * 60)
    else:
        # No prompt → drop into interactive REPL
        interactive_loop(model, tokenizer, args.tokens, args.temp, args.top_k)