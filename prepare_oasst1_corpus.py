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
    END_MESSAGE_TOKEN,
    END_TURN_TOKEN,
    ROLE_TOKENS,
    escape_content_markers,
)
from prepare_oasst1 import (
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_REVISION,
    build_assistant_turn_examples,
)

DEFAULT_OUTPUT = "data/pretraining/input.jsonl"


def build_pretraining_text(
    rows: Iterable[Mapping[str, Any]],
    *,
    max_messages: int = 50_000,
    language: str = "en",
) -> tuple[str, int]:
    """Return the coherent OASST pretraining documents as one compatibility string."""
    documents, message_count = build_pretraining_documents(
        rows,
        max_messages=max_messages,
        language=language,
    )
    return "".join(document["text"] for document in documents), message_count


def build_pretraining_documents(
    rows: Iterable[Mapping[str, Any]],
    *,
    max_messages: int = 50_000,
    language: str = "en",
) -> tuple[list[dict[str, str]], int]:
    """Serialize rank-preferred assistant-turn prefixes as separate documents.

    Sibling responses remain separate, and valid follow-up turns are retained.
    The originating tree ID is used to keep its prefixes in one data split.
    """
    if type(max_messages) is not int or max_messages < 2:
        raise ValueError("max_messages must be an integer of at least 2")
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be a non-empty string")

    # Build one complete root-to-assistant prefix per selected assistant turn.
    conversations = build_assistant_turn_examples(
        rows,
        language=language,
        split="train",
    )
    conversations.sort(
        key=lambda item: (
            str(item.get("source", {}).get("message_tree_id") or ""),
            str(item.get("source", {}).get("assistant_message_id") or ""),
        )
    )

    documents: list[dict[str, str]] = []
    selected_messages = 0
    for conversation in conversations:
        messages = conversation["messages"]
        source = conversation["source"]
        message_ids = source.get("message_ids", [])
        message_count = len(message_ids)
        if message_count < 2:
            continue
        if documents and selected_messages + message_count > max_messages:
            continue

        parts: list[str] = []
        for message in messages:
            role = message["role"]
            content = escape_content_markers(message["content"])
            terminator = (
                END_TURN_TOKEN if role == "assistant" else END_MESSAGE_TOKEN
            )
            parts.append(f"{ROLE_TOKENS[role]}\n{content}{terminator}\n")

        tree_id = str(source["message_tree_id"])
        assistant_message_id = str(
            source.get("assistant_message_id") or message_ids[-1]
        )
        documents.append({
            "id": f"oasst1:{tree_id}:{assistant_message_id}",
            "split_group_id": tree_id,
            "text": "".join(parts),
        })
        selected_messages += message_count
        if selected_messages >= max_messages:
            break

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
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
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
                split_group_id = document.get("split_group_id")
                if split_group_id is not None and (
                    not isinstance(split_group_id, str) or not split_group_id.strip()
                ):
                    raise ValueError(
                        "Each pretraining split_group_id must be a non-empty string"
                    )
                seen_ids.add(document_id)
                record = {"id": document_id, "text": text}
                if split_group_id is not None:
                    record["split_group_id"] = split_group_id
                handle.write(json.dumps(record, ensure_ascii=False))
                handle.write("\n")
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
