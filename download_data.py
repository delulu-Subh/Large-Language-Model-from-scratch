"""Stream a Wikipedia text corpus to the pretraining input path safely."""

from __future__ import annotations

import os
import uuid
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

OUTPUT_FILE = "data/input.txt"
TARGET_MB = 1000  # approximately 1 GB


def save_articles(
    dataset: Iterable[Mapping[str, Any]],
    output_path: str | Path = OUTPUT_FILE,
    target_bytes: int = TARGET_MB * 1024 * 1024,
) -> int:
    """Write streamed article text and atomically replace the existing corpus.

    A failed or interrupted stream leaves the previous input file untouched.
    The byte count includes the UTF-8 encoded paragraph separators.
    """
    if isinstance(target_bytes, bool) or not isinstance(target_bytes, int) or target_bytes < 1:
        raise ValueError("target_bytes must be a positive integer")

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.tmp"
    )
    written = 0

    try:
        with temporary.open("w", encoding="utf-8", newline="") as output:
            for article in dataset:
                content = article["text"].strip()
                if not content:
                    continue

                chunk = content + "\n\n"
                output.write(chunk)
                written += len(chunk.encode("utf-8"))
                if written >= target_bytes:
                    break

            if written == 0:
                raise RuntimeError("The dataset stream produced no non-empty article text")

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
    print(f"Saved approximately {written / (1024 * 1024):.2f} MB to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
