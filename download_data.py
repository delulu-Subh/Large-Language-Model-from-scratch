"""Stream Wikipedia articles as stable-ID JSONL pretraining documents."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

OUTPUT_FILE = "data/input.jsonl"
TARGET_MB = 1000  # approximately 1 GB


def save_articles(
    dataset: Iterable[Mapping[str, Any]],
    output_path: str | Path = OUTPUT_FILE,
    target_bytes: int = TARGET_MB * 1024 * 1024,
) -> int:
    """Write streamed complete articles as JSONL and atomically replace the corpus.

    A failed or interrupted stream leaves the previous input file untouched.
    Each row carries a stable article ID so train/validation/test splits can be
    assigned at document level rather than at an arbitrary token offset.
    """
    if isinstance(target_bytes, bool) or not isinstance(target_bytes, int) or target_bytes < 1:
        raise ValueError("target_bytes must be a positive integer")

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.tmp"
    )
    written = 0
    seen_ids: set[str] = set()

    try:
        with temporary.open("w", encoding="utf-8", newline="\\n") as output:
            for article in dataset:
                content = article.get("text")
                if not isinstance(content, str) or not content.strip():
                    continue

                raw_id = article.get("id")
                if raw_id is None:
                    raw_id = article.get("url") or article.get("title")
                if raw_id is None or not str(raw_id).strip():
                    raise ValueError(
                        "Every Wikipedia article must have a stable id, URL, or title"
                    )
                article_id = str(raw_id)
                if article_id in seen_ids:
                    raise ValueError(f"Duplicate Wikipedia article id: {article_id}")
                seen_ids.add(article_id)

                record = {
                    "id": f"wikipedia:{article_id}",
                    "title": str(article.get("title") or ""),
                    "text": content.strip(),
                }
                chunk = json.dumps(record, ensure_ascii=False) + "\\n"
                output.write(chunk)
                written += len(chunk.encode("utf-8"))
                if written >= target_bytes:
                    break

            if written == 0:
                raise RuntimeError("The dataset stream produced no non-empty article documents")

            output.flush()
            os.fsync(output.fileno())

        os.replace(temporary, destination)
        return written
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "The optional 'datasets' package is required. "
            "Install it with: python -m pip install datasets"
        ) from exc

    dataset = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split="train",
        streaming=True,
    )
    written = save_articles(dataset)
    print(f"Saved approximately {written / (1024 * 1024):.2f} MB of JSONL documents to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
