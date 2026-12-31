"""Prepare a reproducible, reviewed OASST1 text corpus for GPT pretraining."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import uuid
from collections import defaultdict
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

DEFAULT_OUTPUT = "data/pretraining/input.jsonl"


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
        parts.append(f"{role_token}\n{body}{terminator}\n")
    return "".join(parts), len(selected)


def build_pretraining_documents(
    rows: Iterable[Mapping[str, Any]],
    *,
    max_messages: int = 50_000,
    language: str = "en",
) -> tuple[list[dict[str, str]], int]:
    """Serialize complete OASST1 message trees as independently split documents."""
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

    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in eligible:
        tree_id = row.get("message_tree_id")
        group_id = str(tree_id) if isinstance(tree_id, str) and tree_id else row["message_id"]
        groups[group_id].append(row)

    documents: list[dict[str, str]] = []
    selected_messages = 0
    for group_id in sorted(groups):
        group = sorted(
            groups[group_id],
            key=lambda row: (
                str(row.get("created_date") or ""),
                str(row.get("message_id") or ""),
            ),
        )
        # Include whole trees only. The limit is a target; the final document
        # may take the selected message count slightly above max_messages.
        if documents and selected_messages >= max_messages:
            break
        parts: list[str] = []
        for row in group:
            assistant = row["role"] == "assistant"
            role_token = ASSISTANT_TOKEN if assistant else USER_TOKEN
            terminator = END_TURN_TOKEN if assistant else END_MESSAGE_TOKEN
            body = escape_content_markers(str(row["text"]).strip())
            parts.append(f"{role_token}\\n{body}{terminator}\\n")
        documents.append({
            "id": f"oasst1:{group_id}",
            "text": "".join(parts),
        })
        selected_messages += len(group)

    if selected_messages < 2 or not documents:
        raise ValueError("Fewer than two eligible reviewed OASST1 messages remained")
    return documents, selected_messages


def write_documents_jsonl_atomic(
    documents: Iterable[Mapping[str, str]],
    output_path: str | Path,
) -> Path:
    """Write one stable-ID complete document per JSONL record atomically."""
    destination = Path(output_path).expanduser().resolve()
    if destination.exists() and destination.is_dir():
        raise ValueError("output must be a file path, not an existing directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    count = 0
    try:
        with temporary.open("w", encoding="utf-8", newline="\\n") as handle:
            seen_ids: set[str] = set()
            for document in documents:
                document_id = document.get("id")
                text = document.get("text")
                if (
                    not isinstance(document_id, str)
                    or not document_id.strip()
                    or not isinstance(text, str)
                    or not text.strip()
                ):
                    raise ValueError("Each pretraining JSONL document needs non-empty id and text")
                if document_id in seen_ids:
                    raise ValueError(f"Duplicate pretraining document id: {document_id}")
                seen_ids.add(document_id)
                handle.write(json.dumps(
                    {"id": document_id, "text": text},
                    ensure_ascii=False,
                ))
                handle.write("\\n")
                count += 1
            if count == 0:
                raise ValueError("pretraining corpus must contain at least one document")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return destination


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
    documents, message_count = build_pretraining_documents(
        dataset, max_messages=max_messages, language=language
    )
    destination = write_documents_jsonl_atomic(documents, output_path)
    return {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": DATASET_LICENSE,
        "split": "train",
        "language": language,
        "messages": message_count,
        "documents": len(documents),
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
        description="Prepare reviewed OASST1 message trees as JSONL pretraining documents"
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
