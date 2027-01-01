"""Prepare a reviewed English subset of OpenAssistant OASST1 for MiniGPT SFT."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import uuid
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from chat_format import DEFAULT_SYSTEM_PROMPT

DATASET_ID = "OpenAssistant/oasst1"
DATASET_REVISION = "fdf72ae0827c1cda404aff25b6603abec9e3399b"
DATASET_LICENSE = "Apache-2.0"
DEFAULT_OUTPUT = "data/sft/train.jsonl"

_BLOCKED_LABELS = {
    "fails_task",
    "hate_speech",
    "lang_mismatch",
    "not_appropriate",
    "pii",
    "sexual_content",
    "spam",
    "violence",
}


def _has_blocking_label(row: Mapping[str, Any]) -> bool:
    """Reject messages with positive human labels for safety/quality flags."""
    labels = row.get("labels")
    if not isinstance(labels, Mapping):
        return False
    names = labels.get("name")
    values = labels.get("value")
    if isinstance(names, (list, tuple)) and isinstance(values, (list, tuple)):
        for name, value in zip(names, values):
            if name in _BLOCKED_LABELS and _is_positive_flag(value):
                return True
        return False

    # Support the original OASST JSON schema as well as the Parquet viewer's
    # columnar name/value arrays.
    for name, label in labels.items():
        if name not in _BLOCKED_LABELS or not isinstance(label, Mapping):
            continue
        if _is_positive_flag(label.get("value")):
            return True
    return False


def _is_positive_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return value > 0
    return False


def _is_usable_message(
    row: Mapping[str, Any],
    *,
    language: str,
) -> bool:
    """Apply the same conservative eligibility checks to every message in a path."""
    if row.get("role") not in {"prompter", "assistant"}:
        return False
    if str(row.get("lang") or "").casefold() != language.casefold():
        return False
    if row.get("deleted") is True:
        return False
    if row.get("synthetic") is True:
        return False
    if row.get("review_result") is not True:
        return False
    tree_state = row.get("tree_state")
    if tree_state is not None and tree_state != "ready_for_export":
        return False
    text = row.get("text")
    if not isinstance(text, str) or not text.strip():
        return False
    if _has_blocking_label(row):
        return False
    return True


def _rank_value(row: Mapping[str, Any]) -> float:
    """Lower OASST sibling rank is preferred; missing ranks sort last."""
    value = row.get("rank")
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or value < 0
    ):
        return math.inf
    return float(value)


def _path_score(path: list[Mapping[str, Any]]) -> tuple[Any, ...]:
    # Compare sibling ranks lexicographically along the path. A missing rank
    # sorts after a known rank, but does not outweigh an earlier ranked branch.
    return (
        tuple(_rank_value(row) for row in path[1:]),
        -len(path),
        tuple(str(row.get("message_id") or "") for row in path),
    )


def build_best_ranked_conversations(
    rows: Iterable[Mapping[str, Any]],
    *,
    language: str = "en",
    split: str = "train",
) -> list[dict[str, Any]]:
    """Reconstruct one best-ranked complete assistant path per OASST tree."""
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be a non-empty string")
    if not isinstance(split, str) or not split.strip():
        raise ValueError("split must be a non-empty string")

    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Every OASST row must be a mapping")
        message_id = row.get("message_id")
        if not isinstance(message_id, str) or not message_id:
            continue
        if message_id in by_id:
            raise ValueError(f"Duplicate OASST message_id: {message_id}")
        by_id[message_id] = dict(row)

    usable = {
        message_id: row
        for message_id, row in by_id.items()
        if _is_usable_message(row, language=language)
    }
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    roots: list[dict[str, Any]] = []
    for row in usable.values():
        parent_id = row.get("parent_id")
        if parent_id is None:
            if row.get("role") == "prompter":
                roots.append(row)
        elif parent_id in usable:
            children[parent_id].append(row)

    def stable_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            _rank_value(row),
            str(row.get("created_date") or ""),
            str(row.get("message_id") or ""),
        )

    roots.sort(
        key=lambda row: (
            str(row.get("message_tree_id") or ""),
            str(row.get("message_id") or ""),
        )
    )

    examples: list[dict[str, Any]] = []
    seen_tree_ids: set[str] = set()
    for root in roots:
        tree_id = str(root.get("message_tree_id") or root["message_id"])
        if tree_id in seen_tree_ids:
            continue

        best_path: list[Mapping[str, Any]] | None = None
        best_score: tuple[Any, ...] | None = None
        stack: list[tuple[dict[str, Any], list[Mapping[str, Any]], frozenset[str]]] = [
            (root, [root], frozenset({root["message_id"]}))
        ]

        while stack:
            current, path, visited = stack.pop()
            expected_role = (
                "assistant" if current["role"] == "prompter" else "prompter"
            )
            candidates = [
                child
                for child in children.get(current["message_id"], [])
                if child.get("role") == expected_role
                and child["message_id"] not in visited
            ]
            if not candidates:
                if current["role"] == "assistant" and len(path) >= 2:
                    score = _path_score(path)
                    if best_score is None or score < best_score:
                        best_path = path
                        best_score = score
                continue

            for child in reversed(sorted(candidates, key=stable_key)):
                stack.append((
                    child,
                    [*path, child],
                    visited | {child["message_id"]},
                ))

        if best_path is None:
            continue

        conversation_messages = [
            {
                "role": "user" if row["role"] == "prompter" else "assistant",
                "content": row["text"].strip(),
            }
            for row in best_path
        ]
        if any(
            conversation_messages[index]["role"]
            == conversation_messages[index - 1]["role"]
            for index in range(1, len(conversation_messages))
        ):
            continue
        if (
            conversation_messages[0]["role"] != "user"
            or conversation_messages[-1]["role"] != "assistant"
        ):
            continue

        messages = [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            *conversation_messages,
        ]
        examples.append({
            "messages": messages,
            "source": {
                "dataset": DATASET_ID,
                "revision": DATASET_REVISION,
                "license": DATASET_LICENSE,
                "split": split,
                "message_tree_id": tree_id,
                "message_ids": [row["message_id"] for row in best_path],
            },
        })
        seen_tree_ids.add(tree_id)

    return examples



def build_assistant_turn_examples(
    rows: Iterable[Mapping[str, Any]],
    *,
    language: str = "en",
    split: str = "train",
) -> list[dict[str, Any]]:
    """Build one valid root-to-assistant prefix for each eligible assistant turn.

    At each user message, retain only its best-ranked eligible assistant child.
    This keeps sibling answers separate while retaining valid follow-up turns
    as additional training examples.
    """
    if not isinstance(language, str) or not language.strip():
        raise ValueError("language must be a non-empty string")
    if not isinstance(split, str) or not split.strip():
        raise ValueError("split must be a non-empty string")

    by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Every OASST row must be a mapping")
        message_id = row.get("message_id")
        if not isinstance(message_id, str) or not message_id:
            continue
        if message_id in by_id:
            raise ValueError(f"Duplicate OASST message_id: {message_id}")
        by_id[message_id] = dict(row)

    usable = {
        message_id: row
        for message_id, row in by_id.items()
        if _is_usable_message(row, language=language)
    }
    children: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in usable.values():
        parent_id = row.get("parent_id")
        if isinstance(parent_id, str) and parent_id in usable:
            children[parent_id].append(row)

    def stable_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
        return (
            _rank_value(row),
            str(row.get("created_date") or ""),
            str(row.get("message_id") or ""),
        )

    best_assistant_child: dict[str, str] = {}
    for parent_id, candidates in children.items():
        assistant_candidates = [
            child for child in candidates if child.get("role") == "assistant"
        ]
        if assistant_candidates:
            preferred = min(assistant_candidates, key=stable_key)
            best_assistant_child[parent_id] = str(preferred["message_id"])

    targets = sorted(
        (row for row in usable.values() if row.get("role") == "assistant"),
        key=lambda row: (
            str(row.get("message_tree_id") or ""),
            str(row.get("created_date") or ""),
            str(row.get("message_id") or ""),
        ),
    )
    examples: list[dict[str, Any]] = []
    for target in targets:
        target_id = str(target["message_id"])
        parent_id = target.get("parent_id")
        if (
            not isinstance(parent_id, str)
            or best_assistant_child.get(parent_id) != target_id
        ):
            continue

        tree_id = str(target.get("message_tree_id") or "")
        reverse_path: list[Mapping[str, Any]] = []
        visited: set[str] = set()
        current = target
        valid_path = True
        while True:
            current_id = str(current["message_id"])
            if current_id in visited:
                valid_path = False
                break
            visited.add(current_id)
            reverse_path.append(current)

            ancestor_id = current.get("parent_id")
            if ancestor_id is None:
                break
            if not isinstance(ancestor_id, str):
                valid_path = False
                break
            ancestor = usable.get(ancestor_id)
            if ancestor is None or ancestor.get("role") == current.get("role"):
                valid_path = False
                break

            ancestor_tree_id = str(ancestor.get("message_tree_id") or "")
            if tree_id and ancestor_tree_id and ancestor_tree_id != tree_id:
                valid_path = False
                break
            if (
                current.get("role") == "assistant"
                and best_assistant_child.get(ancestor_id) != current_id
            ):
                valid_path = False
                break
            current = ancestor

        if not valid_path:
            continue
        path = list(reversed(reverse_path))
        if not path or path[0].get("role") != "prompter":
            continue
        if path[0].get("parent_id") is not None or path[-1].get("role") != "assistant":
            continue
        roles = [row.get("role") for row in path]
        if any(roles[index] == roles[index - 1] for index in range(1, len(roles))):
            continue

        resolved_tree_id = (
            tree_id
            or str(path[0].get("message_tree_id") or path[0]["message_id"])
        )
        examples.append({
            "messages": [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                *[
                    {
                        "role": "user" if row["role"] == "prompter" else "assistant",
                        "content": row["text"].strip(),
                    }
                    for row in path
                ],
            ],
            "source": {
                "dataset": DATASET_ID,
                "revision": DATASET_REVISION,
                "license": DATASET_LICENSE,
                "split": split,
                "message_tree_id": resolved_tree_id,
                "assistant_message_id": target_id,
                "message_ids": [str(row["message_id"]) for row in path],
            },
        })
    return examples


def build_sft_examples(
    rows: Iterable[Mapping[str, Any]],
    *,
    max_conversations: int = 5000,
    seed: int = 1337,
    language: str = "en",
    split: str = "train",
) -> list[dict[str, Any]]:
    """Build rank-preferred assistant-turn examples from eligible OASST trees."""
    if type(max_conversations) is not int or max_conversations < 1:
        raise ValueError("max_conversations must be a positive integer")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a non-negative integer")

    examples = build_assistant_turn_examples(
        rows,
        language=language,
        split=split,
    )
    if len(examples) < 2:
        raise ValueError(
            "Fewer than two eligible English OASST conversations remained. "
            "Check the selected split and review filters."
        )

    random.Random(seed).shuffle(examples)
    return examples[:max_conversations]


def build_oasst1_evaluation_examples(
    rows: Iterable[Mapping[str, Any]],
    *,
    max_examples: int = 250,
    seed: int = 1337,
) -> list[dict[str, Any]]:
    """Build held-out prompts/references from OASST1's separate validation split."""
    conversations = build_sft_examples(
        rows,
        max_conversations=max_examples,
        seed=seed,
        language="en",
        split="validation",
    )
    examples: list[dict[str, Any]] = []
    for conversation in conversations:
        messages = conversation["messages"]
        if len(messages) < 2 or messages[-1]["role"] != "assistant":
            continue
        prompt_messages = messages[:-1]
        if not prompt_messages or prompt_messages[-1]["role"] != "user":
            continue
        examples.append({
            "category": "oasst1_validation",
            "messages": prompt_messages,
            "reference": messages[-1]["content"],
            "source": conversation["source"],
        })
    if len(examples) < 2:
        raise ValueError("Fewer than two eligible OASST1 validation examples remained")
    return examples


def write_jsonl_atomic(
    examples: Iterable[Mapping[str, Any]],
    output_path: str | Path = DEFAULT_OUTPUT,
) -> tuple[Path, int]:
    """Write the prepared JSONL atomically, preserving any prior file on failure."""
    destination = Path(output_path).expanduser().resolve()
    if destination.exists() and destination.is_dir():
        raise ValueError("output must be a file path, not an existing directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.tmp"
    )
    count = 0

    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as handle:
            for example in examples:
                if not isinstance(example, Mapping) or not isinstance(
                    example.get("messages"), list
                ):
                    raise ValueError("Each prepared example must contain a messages list")
                handle.write(json.dumps(
                    dict(example),
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                ))
                handle.write("\n")
                count += 1

            if count < 2:
                raise ValueError(
                    "At least two prepared conversations are required for SFT"
                )
            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()

    return destination, count


def _sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_oasst1(
    output_path: str | Path = DEFAULT_OUTPUT,
    *,
    max_conversations: int = 5000,
    seed: int = 1337,
    language: str = "en",
    split: str = "train",
) -> dict[str, Any]:
    """Download the pinned OASST1 split and write a filtered SFT JSONL file."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The optional 'datasets' package is required. "
            "Install it with: python -m pip install -r requirements-data.txt"
        ) from exc

    dataset = load_dataset(
        DATASET_ID,
        split=split,
        revision=DATASET_REVISION,
    )
    examples = build_sft_examples(
        dataset,
        max_conversations=max_conversations,
        seed=seed,
        language=language,
        split=split,
    )
    destination, count = write_jsonl_atomic(examples, output_path)
    return {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": DATASET_LICENSE,
        "split": split,
        "language": language,
        "conversations": count,
        "assistant_turn_examples": count,
        "example_unit": "rank_preferred_assistant_turn",
        "output": str(destination),
        "sha256": _sha256_file(destination),
    }


def prepare_oasst1_evaluation(
    output_path: str | Path = "data/evaluation/oasst1-validation.jsonl",
    *,
    max_examples: int = 250,
    seed: int = 1337,
) -> dict[str, Any]:
    """Prepare references from the Hub's separate validation split."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The optional 'datasets' package is required. "
            "Install it with: python -m pip install -r requirements-data.txt"
        ) from exc

    dataset = load_dataset(
        DATASET_ID,
        split="validation",
        revision=DATASET_REVISION,
    )
    examples = build_oasst1_evaluation_examples(
        dataset,
        max_examples=max_examples,
        seed=seed,
    )
    destination, count = write_jsonl_atomic(examples, output_path)
    return {
        "dataset": DATASET_ID,
        "revision": DATASET_REVISION,
        "license": DATASET_LICENSE,
        "split": "validation",
        "examples": count,
        "output": str(destination),
        "sha256": _sha256_file(destination),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare reviewed English OASST1 conversations for MiniGPT SFT"
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--max-conversations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--language", default="en")
    parser.add_argument("--split", default="train")
    parser.add_argument("--evaluation", action="store_true", help="Prepare the separate OASST1 validation split as prompts and references")
    parser.add_argument("--max-examples", type=int, default=250, help="Maximum held-out evaluation examples when --evaluation is set")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.evaluation:
        if args.split != "validation":
            raise SystemExit("--evaluation requires --split validation")
        report = prepare_oasst1_evaluation(
            args.output,
            max_examples=args.max_examples,
            seed=args.seed,
        )
    else:
        report = prepare_oasst1(
            args.output,
            max_conversations=args.max_conversations,
            seed=args.seed,
            language=args.language,
            split=args.split,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
