"""Conversation serialization shared by SFT and inference.

Role markers are ordinary text encoded by the repository's existing BPE
vocabulary. This preserves compatibility with existing tokenizer and
checkpoint files; SFT teaches the model what these markers mean.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

SYSTEM_TOKEN = "<|system|>"
USER_TOKEN = "<|user|>"
ASSISTANT_TOKEN = "<|assistant|>"
END_MESSAGE_TOKEN = "<|end|>"
END_TURN_TOKEN = "<|end_of_turn|>"

ROLE_TOKENS = {
    "system": SYSTEM_TOKEN,
    "user": USER_TOKEN,
    "assistant": ASSISTANT_TOKEN,
}

DEFAULT_SYSTEM_PROMPT = (
    "You are MiniGPT, a concise and careful conversational assistant. "
    "Answer using the information you know. If you are uncertain, say so. "
    "Do not invent facts, sources, or capabilities."
)

# Structural markers are plain text in the current tokenizer. Escape their
# exact spellings inside user/system/assistant content so content cannot be
# confused with a role boundary or end-of-turn marker.
CONTENT_MARKERS = (
    SYSTEM_TOKEN,
    USER_TOKEN,
    ASSISTANT_TOKEN,
    END_MESSAGE_TOKEN,
    END_TURN_TOKEN,
)


def escape_content_markers(content: str) -> str:
    """Escape structural marker spellings occurring inside message content."""
    for marker in CONTENT_MARKERS:
        content = content.replace(marker, marker.replace("<|", "<\\|", 1))
    return content




def validate_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    """Validate and normalize a list of role/content messages."""
    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)):
        raise TypeError("messages must be a sequence of message objects")
    if not messages:
        raise ValueError("at least one message is required")

    normalized: list[dict[str, str]] = []
    expected_role = "user"
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise TypeError(f"message {index} must be an object")
        role = message.get("role")
        content = message.get("content")
        if not isinstance(role, str) or role not in ROLE_TOKENS:
            raise ValueError(
                f"message {index} has unsupported role {role!r}; "
                "expected system, user, or assistant"
            )
        if not isinstance(content, str):
            raise TypeError(f"message {index} content must be a string")
        if role == "system" and index != 0:
            raise ValueError("a system message is only allowed as the first message")
        if role == "system":
            normalized.append({"role": role, "content": content})
            continue
        if role != expected_role:
            raise ValueError(
                f"message {index} expected role {expected_role!r}, got {role!r}"
            )
        expected_role = "assistant" if role == "user" else "user"
        normalized.append({"role": role, "content": content})
    return normalized


def _append(
    encoded: list[int],
    loss_mask: list[bool],
    tokenizer: Any,
    text: str,
    supervise: bool,
) -> None:
    token_ids = tokenizer.encode(text)
    encoded.extend(token_ids)
    loss_mask.extend([supervise] * len(token_ids))


def encode_messages(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    append_assistant_prefix: bool = False,
) -> tuple[list[int], list[bool]]:
    """Encode a conversation and return token IDs plus assistant-loss mask.

    Every user/system segment is masked. Assistant body tokens and the
    end-of-turn marker are supervised. Encoding each delimiter/content segment
    independently guarantees that inference and SFT use identical boundaries,
    even though the current BPE tokenizer has no reserved special-token IDs.
    """
    normalized = validate_messages(messages)
    encoded: list[int] = []
    loss_mask: list[bool] = []

    for message in normalized:
        role = message["role"]
        is_assistant = role == "assistant"
        _append(encoded, loss_mask, tokenizer, ROLE_TOKENS[role] + "\n", False)
        _append(
            encoded,
            loss_mask,
            tokenizer,
            escape_content_markers(message["content"]),
            is_assistant,
        )
        terminator = END_TURN_TOKEN if is_assistant else END_MESSAGE_TOKEN
        _append(encoded, loss_mask, tokenizer, terminator, is_assistant)
        _append(encoded, loss_mask, tokenizer, "\n", False)

    if append_assistant_prefix:
        _append(encoded, loss_mask, tokenizer, ASSISTANT_TOKEN + "\n", False)

    return encoded, loss_mask


def encode_prompt(tokenizer: Any, messages: Sequence[Mapping[str, Any]]) -> list[int]:
    """Build the model input for the next assistant turn."""
    token_ids, _ = encode_messages(
        tokenizer, messages, append_assistant_prefix=True
    )
    return token_ids
