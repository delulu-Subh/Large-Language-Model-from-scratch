"""Local conversational REPL powered only by this repository's own GPT model."""

from __future__ import annotations

import argparse
import codecs
import math
import torch
from torch.nn import functional as F

from chat_format import (
    DEFAULT_SYSTEM_PROMPT,
    END_TURN_TOKEN,
    encode_prompt,
)
from checkpoint_utils import load_model_checkpoint, validate_tokenizer_checkpoint
from tokenizer import BPETokenizer


def _trim_history(
    messages: list[dict[str, str]],
    tokenizer: BPETokenizer,
    block_size: int,
    max_new_tokens: int,
) -> list[dict[str, str]]:
    """Trim old turns and reserve as much response room as the latest prompt allows.

    max_new_tokens is an upper bound. The system prompt and latest user message
    are never discarded; when they are long, the available generation budget
    is reduced to the remaining context window.
    """
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")
    if block_size < 2:
        raise ValueError("Model context window must be at least 2 tokens")
    if not messages:
        raise ValueError("At least one user message is required")

    candidate = [dict(message) for message in messages]
    system = (
        candidate[:1]
        if candidate and candidate[0]["role"] == "system"
        else []
    )
    latest_message = candidate[-1:]
    minimum_prompt = system + latest_message
    minimum_prompt_tokens = len(encode_prompt(tokenizer, minimum_prompt))
    available_generation_tokens = block_size - minimum_prompt_tokens
    if available_generation_tokens < 1:
        raise ValueError(
            "The system instructions and latest user message leave no room "
            f"for generation in the {block_size}-token context window. "
            "Shorten the prompt or system instructions."
        )

    reserved = min(max_new_tokens, available_generation_tokens)
    prompt_budget = block_size - reserved

    while len(encode_prompt(tokenizer, candidate)) > prompt_budget:
        system = (
            candidate[:1]
            if candidate and candidate[0]["role"] == "system"
            else []
        )
        history = candidate[len(system):]
        if len(history) <= 1:
            raise ValueError(
                "The system instructions and latest user message exceed the "
                f"available context ({prompt_budget} tokens). Shorten the prompt."
            )
        if (
            len(history) >= 2
            and history[0]["role"] == "user"
            and history[1]["role"] == "assistant"
        ):
            del history[:2]
        else:
            del history[0]
        candidate = system + history

    return candidate


def _apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    if not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in the interval (0, 1]")
    if top_p == 1.0:
        return logits
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    remove = cumulative_probs > top_p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    indices_to_remove = torch.zeros_like(remove).scatter(
        -1, sorted_indices, remove
    )
    return logits.masked_fill(indices_to_remove, float("-inf"))


def iter_reply_chunks(
    model: torch.nn.Module,
    tokenizer: BPETokenizer,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    greedy: bool = False,
):
    """Yield inference chunks in evaluation and inference modes."""
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            yield from _iter_reply_chunks_impl(
                model,
                tokenizer,
                messages,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                greedy=greedy,
            )
    finally:
        model.train(was_training)


def _iter_reply_chunks_impl(
    model: torch.nn.Module,
    tokenizer: BPETokenizer,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    greedy: bool = False,
):
    """Yield decoded assistant text without exposing the end-of-turn marker.

    A rolling token buffer delays only a possible prefix of the stop sequence.
    The incremental UTF-8 decoder prevents replacement characters when a BPE
    token ends in the middle of a multi-byte character.
    """
    if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and greater than zero")
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0:
        raise ValueError("top_k must be zero (disabled) or a positive integer")
    if isinstance(top_p, bool) or not math.isfinite(top_p) or not 0.0 < top_p <= 1.0:
        raise ValueError("top_p must be in the interval (0, 1]")

    device = next(model.parameters()).device
    prompt_ids = encode_prompt(tokenizer, messages)
    block_size = model.config.block_size
    if len(prompt_ids) >= block_size:
        raise ValueError("Prompt leaves no room for generation; shorten the conversation")

    generation_budget = min(max_new_tokens, block_size - len(prompt_ids))
    stop_ids = tokenizer.encode(END_TURN_TOKEN)
    if not stop_ids:
        raise RuntimeError("Tokenizer produced no tokens for the assistant end marker")

    sequence = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    pending: list[int] = []
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

    cached_forward = getattr(model, "forward_cached", None)
    use_kv_cache = callable(cached_forward)
    past_key_values = None
    logits = None
    if use_kv_cache:
        logits, past_key_values = cached_forward(sequence)

    for generation_index in range(generation_budget):
        if use_kv_cache:
            next_logits = logits[:, -1, :] / temperature
        else:
            model_input = sequence[:, -block_size:]
            logits, _ = model(model_input)
            next_logits = logits[:, -1, :] / temperature

        if greedy:
            # Explicit argmax guarantees deterministic decoding, including
            # when multiple vocabulary items share the maximum logit.
            next_token = torch.argmax(
                next_logits, dim=-1, keepdim=True
            )
        else:
            if top_k:
                if top_k > next_logits.size(-1):
                    raise ValueError("top_k cannot exceed the model vocabulary size")
                top_indices = torch.topk(
                    next_logits, k=top_k, dim=-1
                ).indices
                keep = torch.zeros_like(next_logits, dtype=torch.bool)
                keep.scatter_(dim=-1, index=top_indices, value=True)
                next_logits = next_logits.masked_fill(~keep, float("-inf"))
            next_logits = _apply_top_p(next_logits, top_p)
            probabilities = F.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probabilities, num_samples=1)
        token_id = int(next_token.item())
        if token_id == getattr(tokenizer, "eos_token_id", None):
            break
        pending.append(token_id)
        sequence = torch.cat((sequence, next_token), dim=1)

        if (
            len(pending) >= len(stop_ids)
            and pending[-len(stop_ids):] == stop_ids
        ):
            del pending[-len(stop_ids):]
            break

        if use_kv_cache and generation_index + 1 < generation_budget:
            logits, past_key_values = cached_forward(
                next_token,
                past_key_values,
            )

        # Keep the longest suffix that could still become the stop marker.
        keep = 0
        for prefix_length in range(min(len(stop_ids), len(pending)), 0, -1):
            if pending[-prefix_length:] == stop_ids[:prefix_length]:
                keep = prefix_length
                break

        emit_count = len(pending) - keep
        if emit_count:
            emitted = pending[:emit_count]
            del pending[:emit_count]
            chunk = decoder.decode(
                b"".join(tokenizer.vocab[item] for item in emitted),
                final=False,
            )
            if chunk:
                yield chunk

    if pending:
        # Generation may stop at max_new_tokens in the middle of the textual
        # end marker. Keep that possible prefix buffered during streaming, and
        # discard it here rather than leaking a partial control token to users.
        incomplete_stop_prefix = 0
        for prefix_length in range(min(len(stop_ids), len(pending)), 0, -1):
            if pending[-prefix_length:] == stop_ids[:prefix_length]:
                incomplete_stop_prefix = prefix_length
                break
        if incomplete_stop_prefix:
            del pending[-incomplete_stop_prefix:]

    if pending:
        chunk = decoder.decode(
            b"".join(tokenizer.vocab[item] for item in pending),
            final=False,
        )
        if chunk:
            yield chunk

    final_chunk = decoder.decode(b"", final=True)
    if final_chunk:
        yield final_chunk


def generate_reply(
    model: torch.nn.Module,
    tokenizer: BPETokenizer,
    messages: list[dict[str, str]],
    *,
    max_new_tokens: int = 96,
    temperature: float = 0.7,
    top_k: int = 40,
    top_p: float = 0.9,
    greedy: bool = False,
) -> str:
    """Generate one complete assistant turn using the shared token streamer."""
    return "".join(iter_reply_chunks(
        model,
        tokenizer,
        messages,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        greedy=greedy,
    )).strip()


def run_chat(args: argparse.Namespace) -> None:
    device = torch.device(
        args.device or (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    )
    model, checkpoint = load_model_checkpoint(args.checkpoint, device)
    tokenizer = BPETokenizer.load(args.tokenizer)
    fingerprint_verified = validate_tokenizer_checkpoint(
        args.tokenizer, checkpoint
    )
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary ({len(tokenizer)}) does not match model "
            f"vocabulary ({model.config.vocab_size})"
        )

    print("MiniGPT local chat")
    print(f"Model parameters: {model.num_parameters():,} | Device: {device}")
    print(f"Checkpoint step: {checkpoint.get('step', 'unknown')}")
    print(
        "Tokenizer fingerprint: "
        + ("verified" if fingerprint_verified else "legacy / unverified")
    )
    training = checkpoint.get("training") or {}
    if not isinstance(training, dict) or training.get("method") != "assistant_only_sft":
        print(
            "WARNING: This is not marked as instruction fine-tuned. "
            "Expect raw or incoherent text until assistant-only SFT is completed."
        )
    print("Commands: /reset, /exit")
    print("No hosted LLM API is used. Response quality depends on model training.\n")

    system_prompt = args.system_prompt
    messages = [{"role": "system", "content": system_prompt}]
    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            break
        if not user_text:
            continue
        if user_text.lower() in {"/exit", "/quit"}:
            print("Session ended.")
            break
        if user_text.lower() == "/reset":
            messages = [{"role": "system", "content": system_prompt}]
            print("Conversation context cleared.\n")
            continue

        messages.append({"role": "user", "content": user_text})
        try:
            context = _trim_history(
                messages, tokenizer, model.config.block_size, args.max_new_tokens
            )
            reply = generate_reply(
                model,
                tokenizer,
                context,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            )
        except (ValueError, RuntimeError) as exc:
            messages.pop()
            print(f"MiniGPT: {exc}\n")
            continue

        if not reply:
            reply = (
                "I could not produce a response. The current checkpoint may "
                "not be instruction-tuned yet."
            )
        messages = context + [{"role": "assistant", "content": reply}]
        print(f"MiniGPT: {reply}\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Chat with your local MiniGPT checkpoint"
    )
    parser.add_argument("--checkpoint", default="checkpoint_50mb.pt")
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT)
    parser.add_argument("--device", default=None)
    return parser


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    if arguments.max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be positive")
    if arguments.top_k < 0:
        raise SystemExit("--top-k must be zero (disabled) or positive")
    if not 0.0 < arguments.top_p <= 1.0:
        raise SystemExit("--top-p must be in the interval (0, 1]")
    run_chat(arguments)
