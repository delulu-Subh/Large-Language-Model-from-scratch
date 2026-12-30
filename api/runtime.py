"""Own-model inference runtime shared by the CLI and web API."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Iterator

import torch

from chat import _trim_history, iter_reply_chunks
from chat_format import DEFAULT_SYSTEM_PROMPT
from checkpoint_utils import load_model_checkpoint, validate_tokenizer_checkpoint
from tokenizer import BPETokenizer


class MiniGPTRuntime:
    """Loads a local checkpoint once and serializes inference access."""

    def __init__(
        self,
        checkpoint_path: str | Path,
        tokenizer_path: str | Path,
        *,
        device: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.checkpoint_path = str(checkpoint_path)
        self.tokenizer_path = str(tokenizer_path)
        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available()
                else "mps" if torch.backends.mps.is_available()
                else "cpu"
            )
        )
        self.system_prompt = system_prompt
        self._lock = threading.Lock()

        self.model, self.checkpoint = load_model_checkpoint(
            self.checkpoint_path, self.device
        )
        self.tokenizer = BPETokenizer.load(self.tokenizer_path)
        self.tokenizer_fingerprint_verified = validate_tokenizer_checkpoint(
            self.tokenizer_path, self.checkpoint
        )
        if len(self.tokenizer) != self.model.config.vocab_size:
            raise ValueError(
                f"Tokenizer vocabulary ({len(self.tokenizer)}) does not match "
                f"model vocabulary ({self.model.config.vocab_size})"
            )

    def model_info(self) -> dict[str, Any]:
        config = self.model.config
        training_metadata = self.checkpoint.get("training") or {}
        if not isinstance(training_metadata, dict):
            training_metadata = {}
        training_method = str(training_metadata.get("method") or "pretraining")
        return {
            "name": "MiniGPT",
            "status": "ready",
            "parameters": self.model.num_parameters(),
            "layers": config.n_layer,
            "attention_heads": config.n_head,
            "embedding_dimension": config.n_embd,
            "context_length": config.block_size,
            "vocabulary_size": len(self.tokenizer),
            "device": str(self.device),
            "checkpoint_step": self.checkpoint.get("step"),
            "validation_loss": self.checkpoint.get("val_loss"),
            "instruction_tuned": training_method == "assistant_only_sft",
            "training_method": training_method,
            "tokenizer_fingerprint_verified": self.tokenizer_fingerprint_verified,
            "external_llm": False,
        }

    def stream_reply(
        self,
        messages: list[dict[str, str]],
        *,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
    ) -> Iterator[str]:
        """Stream one assistant turn using the repository's own GPT weights."""
        context = _trim_history(
            messages,
            self.tokenizer,
            self.model.config.block_size,
            max_new_tokens,
        )
        # A single local model instance is shared across API requests. Serialize
        # decoding to avoid overlapping generation loops on one device.
        with self._lock:
            yield from iter_reply_chunks(
                self.model,
                self.tokenizer,
                context,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
            )
