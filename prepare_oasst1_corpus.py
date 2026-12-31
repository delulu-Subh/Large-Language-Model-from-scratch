"""Prepare a reproducible, reviewed OASST1 text corpus for GPT pretraining."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from chat_format import (
    END_MESSAGE_TOKEN, END_TURN_TOKEN, ROLE_TOKENS, escape_content_markers,
)
from prepare_oasst1 import (
    DATASET_ID, DATASET_LICENSE, DATASET_REVISION, build_sft_examples,
)

DEFAULT_OUTPUT = "data/pretraining/input.jsonl"


def build_pretraining_text(
    rows: Iterable[Mapping[str, Any]],
    *,
    max_messages: int = 50_000,
    language: str = "en",
) -> tuple[str, int]:
    """Serialize complete, best-ranked OASST conversation paths as JSONL docs."""
    if type(max_messages) is not int or max_messages < 2:
        raise ValueError("max_messages must be an integer of at least 2")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be a non-empty string")

    try:
        conversations = build_sft_examples(
            rows,
            max_conversations=max_messages,
            seed=1337,
            language=language,
            split="pretraining",
            require_two=False,
        )
    except ValueError as exc:
        if "Fewer than 1 eligible" in str(exc):
            raise ValueError(
                "Fewer than two eligible reviewed OASST1 messages in complete "
                "conversation paths remained."
            ) from exc
        raise
    conversations.sort(
        key=lambda item: str(item["source"]["message_tree_id"])
    )

    records: list[str] = []
    included_messages = 0
    for conversation in conversations:
        messages = conversation["messages"]
        message_count = len(messages) - 1
        if included_messages + message_count > max_messages:
            continue

        parts: list[str] = []
        for message in messages:
            role = message["role"]
            terminator = (
                END_TURN_TOKEN if role == "assistant" else END_MESSAGE_TOKEN
            )
            body = escape_content_markers(message["content"])
            parts.append(f"{ROLE_TOKENS[role]}\n{body}{terminator}\n")

        records.append(json.dumps(
            {
                "id": str(conversation["source"]["message_tree_id"]),
                "text": "".join(parts),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ))
        included_messages += message_count

    if included_messages < 2:
        raise ValueError(
            "Fewer than two eligible reviewed OASST1 messages in complete "
            "conversation paths remained."
        )
    return "\n".join(records) + "\n", included_messages

def write_text_atomic(text: str, output_path: str | Path) -> Path:
    """Write a UTF-8 corpus atomically without replacing prior data on failure."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("pretraining corpus must be a non-empty string")
    destination = Path(output_path).expanduser().resolve()
    if destination.exists() and destination.is_dir():
        raise ValueError("output must be a file path, not an existing directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_oasst1_corpus(
    output_path: str | Path = DEFAULT_OUTPUT,
    *,
    max_messages: int = 50_000,
    language: str = "en",
) -> dict[str, Any]:
    """Download the pinned OASST1 train split and write its reviewed text corpus."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The optional 'datasets' package is required. "
            "Install it with: python -m pip install -r requirements-data.txt"
        ) from exc

    dataset = load_dataset(DATASET_ID, split="train", revision=DATASET_REVISION)
    corpus, message_count = build_pretraining_text(
        dataset, max_messages=max_messages, language=language
    )
    destination = write_text_atomic(corpus, output_path)
    return {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": DATASET_LICENSE,
        "split": "train",
        "language": language,
        "messages": message_count,
        "conversations": sum(1 for line in corpus.splitlines() if line.strip()),
        "bytes": destination.stat().st_size,
        "output": str(destination),
        "sha256": sha256_file(destination),
        "filtering": {
            "reviewed_only": True,
            "english_only": language == "en",
            "deleted_excluded": True,
            "synthetic_excluded": True,
            "blocked_content_labels_excluded": True,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare reviewed OASST1 messages as GPT pretraining text"
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--max-messages", type=int, default=50_000)
    parser.add_argument("--language", default="en")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = prepare_oasst1_corpus(
        args.output, max_messages=args.max_messages, language=args.language
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
