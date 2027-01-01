"""Deterministic, document-level token preparation for MiniGPT pretraining."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np


SPLIT_ALGORITHM = "sha256-split-group-id-mod-100-v2"
TOKEN_LAYOUT = "independent-document-context-windows-v1"
TRAIN_PERCENT = 80
VALIDATION_PERCENT = 10


def document_split(
    document_id: str,
    *,
    split_group_id: str | None = None,
    train_fraction: float = TRAIN_PERCENT / 100,
    validation_fraction: float = VALIDATION_PERCENT / 100,
) -> str:
    """Assign a document group deterministically to train, validation, or test."""
    if not isinstance(document_id, str) or not document_id.strip():
        raise ValueError("document id must be a non-empty string")
    if split_group_id is not None and (
        not isinstance(split_group_id, str) or not split_group_id.strip()
    ):
        raise ValueError("split_group_id must be a non-empty string when supplied")
    if (
        not 0.0 < train_fraction < 1.0
        or not 0.0 < validation_fraction < 1.0
        or train_fraction + validation_fraction >= 1.0
    ):
        raise ValueError("train and validation fractions must leave a non-empty test fraction")
    train_cutoff = round(train_fraction * 100)
    validation_cutoff = train_cutoff + round(validation_fraction * 100)
    split_key = split_group_id if split_group_id is not None else document_id
    digest = hashlib.sha256(split_key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big") % 100
    if bucket < train_cutoff:
        return "train"
    if bucket < validation_cutoff:
        return "val"
    return "test"


def iter_documents(path: str | Path) -> Iterator[dict[str, str]]:
    """Read JSONL documents with stable IDs while rejecting malformed records."""
    source = Path(path)
    seen_ids: set[str] = set()
    with source.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL document at {source}:{line_number}: {exc.msg}"
                ) from exc
            if not isinstance(record, Mapping):
                raise ValueError(
                    f"JSONL document at {source}:{line_number} must be an object"
                )
            document_id = record.get("id")
            text = record.get("text")
            if not isinstance(document_id, str) or not document_id.strip():
                raise ValueError(
                    f"JSONL document at {source}:{line_number} requires a non-empty string id"
                )
            if document_id in seen_ids:
                raise ValueError(f"Duplicate document id {document_id!r} at line {line_number}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"JSONL document at {source}:{line_number} requires non-empty text"
                )
            split_group_id = record.get("split_group_id")
            if split_group_id is not None and (
                not isinstance(split_group_id, str) or not split_group_id.strip()
            ):
                raise ValueError(
                    f"JSONL document at {source}:{line_number} has an invalid split_group_id"
                )
            seen_ids.add(document_id)
            document = {"id": document_id, "text": text}
            if split_group_id is not None:
                document["split_group_id"] = split_group_id
            yield document


def training_text_sample(
    path: str | Path,
    *,
    max_chars: int,
    max_data_chars: int,
    train_fraction: float = TRAIN_PERCENT / 100,
    validation_fraction: float = VALIDATION_PERCENT / 100,
) -> str:
    """Collect a bounded tokenizer sample from training documents only."""
    if type(max_chars) is not int or max_chars < 1:
        raise ValueError("max_chars must be a positive integer")
    if type(max_data_chars) is not int or max_data_chars < 1:
        raise ValueError("max_data_chars must be a positive integer")
    parts: list[str] = []
    sampled_chars = 0
    visited_chars = 0
    for document in iter_documents(path):
        if visited_chars >= max_data_chars or sampled_chars >= max_chars:
            break
        visited_chars += len(document["text"])
        if document_split(
            document["id"],
            split_group_id=document.get("split_group_id"),
            train_fraction=train_fraction,
            validation_fraction=validation_fraction,
        ) != "train":
            continue
        remaining = min(max_chars - sampled_chars, max_data_chars - (visited_chars - len(document["text"])))
        sample = document["text"][:remaining]
        if sample:
            parts.append(sample)
            sampled_chars += len(sample)
    sample_text = "\n".join(parts)
    if not sample_text.strip():
        raise ValueError("No training documents were available for tokenizer training")
    return sample_text


def write_token_splits(
    source_path: str | Path,
    tokenizer: Any,
    train_path: str | Path,
    val_path: str | Path,
    test_path: str | Path,
    *,
    eos_token_id: int,
    block_size: int,
    max_data_chars: int,
    train_fraction: float = TRAIN_PERCENT / 100,
    validation_fraction: float = VALIDATION_PERCENT / 100,
) -> dict[str, Any]:
    """Encode each complete document once and stream it to its hashed split."""
    if type(eos_token_id) is not int or not 0 <= eos_token_id < len(tokenizer):
        raise ValueError("EOS token ID must be within the tokenizer vocabulary")
    if type(block_size) is not int or block_size < 1:
        raise ValueError("block_size must be a positive integer")
    if type(max_data_chars) is not int or max_data_chars < 1:
        raise ValueError("max_data_chars must be a positive integer")

    destinations = {
        "train": Path(train_path),
        "val": Path(val_path),
        "test": Path(test_path),
    }
    temporary = {
        split: path.with_name(path.name + ".tmp")
        for split, path in destinations.items()
    }
    for path in destinations.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    counts = {
        split: {"documents": 0, "tokens": 0, "ranges": []}
        for split in destinations
    }
    source_chars = 0
    try:
        with (
            temporary["train"].open("wb") as train_file,
            temporary["val"].open("wb") as val_file,
            temporary["test"].open("wb") as test_file,
        ):
            outputs = {
                "train": train_file,
                "val": val_file,
                "test": test_file,
            }
            for document in iter_documents(source_path):
                if source_chars >= max_data_chars:
                    break
                text = document["text"]
                if source_chars + len(text) > max_data_chars:
                    # Keep documents atomic: do not truncate a document at the limit.
                    break
                source_chars += len(text)
                split = document_split(
                    document["id"],
                    split_group_id=document.get("split_group_id"),
                    train_fraction=train_fraction,
                    validation_fraction=validation_fraction,
                )
                token_ids = tokenizer.encode(text)
                if not token_ids:
                    continue
                if any(type(token_id) is not int or not 0 <= token_id < len(tokenizer) for token_id in token_ids):
                    raise ValueError(
                        f"Tokenizer produced an out-of-range ID for document {document['id']!r}"
                    )
                token_offset = counts[split]["tokens"]
                token_ids.append(eos_token_id)
                np.asarray(token_ids, dtype=np.uint16).tofile(outputs[split])
                counts[split]["ranges"].append({
                    "id": document["id"],
                    "offset": token_offset,
                    "length": len(token_ids),
                })
                counts[split]["documents"] += 1
                counts[split]["tokens"] += len(token_ids)

            for handle in outputs.values():
                handle.flush()
                os.fsync(handle.fileno())

        for split, path in destinations.items():
            valid_starts = sum(
                max(int(item["length"]) - 1, 0)
                for item in counts[split]["ranges"]
            )
            if valid_starts < 1:
                raise ValueError(
                    f"The {split} split contains no document with at least two tokens. "
                    "Add more source documents or adjust the deterministic split."
                )

        for split, path in destinations.items():
            os.replace(temporary[split], path)
    finally:
        for path in temporary.values():
            if path.exists():
                path.unlink()

    return {
        "split_algorithm": SPLIT_ALGORITHM,
        "source_characters_encoded": source_chars,
        "splits": counts,
    }
