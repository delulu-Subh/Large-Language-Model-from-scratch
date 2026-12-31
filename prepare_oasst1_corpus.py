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
    ASSISTANT_TOKEN, END_MESSAGE_TOKEN, END_TURN_TOKEN, USER_TOKEN,
    escape_content_markers,
)
from prepare_oasst1 import (
    DATASET_ID, DATASET_LICENSE, DATASET_REVISION, _is_usable_message,
)

DEFAULT_OUTPUT = "data/pretraining/input.txt"


def build_pretraining_text(
    rows: Iterable[Mapping[str, Any]],
    *,
    max_messages: int = 50_000,
    language: str = "en",
) -> tuple[str, int]:
    """Serialize eligible OASST1 messages using the chat role markers."""
    if type(max_messages) is not int or max_messages < 2:
        raise ValueError("max_messages must be an integer of at least 2")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be a non-empty string")

    eligible: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Every OASST1 row must be a mapping")
        message_id = row.get("message_id")
        if not isinstance(message_id, str) or not message_id:
            continue
        if message_id in seen_ids:
            raise ValueError(f"Duplicate OASST message_id: {message_id}")
        seen_ids.add(message_id)
        if _is_usable_message(row, language=language):
            eligible.append(dict(row))

    eligible.sort(
        key=lambda row: (
            str(row.get("message_tree_id") or ""),
            str(row.get("created_date") or ""),
            str(row.get("message_id") or ""),
        )
    )
    selected = eligible[:max_messages]
    if len(selected) < 2:
        raise ValueError("Fewer than two eligible reviewed OASST1 messages remained")

    parts: list[str] = []
    for row in selected:
        assistant = row["role"] == "assistant"
        role_token = ASSISTANT_TOKEN if assistant else USER_TOKEN
        terminator = END_TURN_TOKEN if assistant else END_MESSAGE_TOKEN
        body = escape_content_markers(str(row["text"]).strip())
        parts.append(f"{role_token}\\n{body}{terminator}\\n\\n")
    return "".join(parts), len(selected)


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
        with temporary.open("w", encoding="utf-8", newline="\\n") as handle:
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
