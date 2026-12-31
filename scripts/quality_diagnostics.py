"""Lexical repetition diagnostics for MiniGPT held-out evaluation reports.

These metrics inspect decoded outputs. They are useful for spotting degeneration
and phrase loops, but they are not a substitute for correctness, safety, or
human evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_WORD_PATTERN = re.compile(r"\\w+|[^\\w\\s]", flags=re.UNICODE)


def analyze_prediction(
    prediction: str,
    *,
    ngram_size: int = 3,
    repeat_rate_threshold: float = 0.35,
    max_ngram_repetitions: int = 3,
) -> dict[str, Any]:
    """Measure lexical diversity and repeated n-grams in one decoded output."""
    if not isinstance(prediction, str):
        raise TypeError("prediction must be a string")
    if type(ngram_size) is not int or ngram_size < 1:
        raise ValueError("ngram_size must be a positive integer")
    if (
        isinstance(repeat_rate_threshold, bool)
        or not isinstance(repeat_rate_threshold, (int, float))
        or not 0.0 <= repeat_rate_threshold <= 1.0
    ):
        raise ValueError("repeat_rate_threshold must be between 0 and 1")
    if type(max_ngram_repetitions) is not int or max_ngram_repetitions < 2:
        raise ValueError("max_ngram_repetitions must be an integer of at least 2")

    tokens = _WORD_PATTERN.findall(prediction.casefold())
    ngrams = [
        tuple(tokens[index:index + ngram_size])
        for index in range(max(0, len(tokens) - ngram_size + 1))
    ]
    counts = Counter(ngrams)
    total_ngrams = len(ngrams)
    repeated_occurrences = sum(count - 1 for count in counts.values())
    repeated_ngram_rate = (
        repeated_occurrences / total_ngrams if total_ngrams else 0.0
    )
    max_occurrences = max(counts.values(), default=0)
    unique_token_ratio = len(set(tokens)) / len(tokens) if tokens else 0.0
    distinct_ngram_ratio = (
        len(counts) / total_ngrams if total_ngrams else None
    )

    return {
        "token_count": len(tokens),
        "unique_token_ratio": unique_token_ratio,
        "ngram_size": ngram_size,
        "ngram_count": total_ngrams,
        "distinct_ngram_ratio": distinct_ngram_ratio,
        "repeated_ngram_rate": repeated_ngram_rate,
        "max_ngram_occurrences": max_occurrences,
        "empty_output": not bool(tokens),
        "suspected_repetition": bool(tokens) and (
            repeated_ngram_rate >= repeat_rate_threshold
            or max_occurrences >= max_ngram_repetitions
        ),
    }


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def summarize_examples(
    examples: list[dict[str, Any]],
    *,
    repeat_rate_threshold: float,
) -> dict[str, Any]:
    """Summarize per-example diagnostics without hiding empty or short outputs."""
    if not examples:
        return {
            "examples": 0,
            "empty_outputs": 0,
            "empty_output_rate": 0.0,
            "suspected_repetition_count": 0,
            "suspected_repetition_rate": 0.0,
            "mean_token_count": None,
            "mean_unique_token_ratio": None,
            "mean_distinct_ngram_ratio": None,
            "mean_repeated_ngram_rate": None,
            "repeat_rate_threshold": repeat_rate_threshold,
        }

    distinct_values = [
        item["distinct_ngram_ratio"]
        for item in examples
        if item["distinct_ngram_ratio"] is not None
    ]
    count = len(examples)
    empty_count = sum(item["empty_output"] for item in examples)
    repetition_count = sum(item["suspected_repetition"] for item in examples)
    return {
        "examples": count,
        "empty_outputs": empty_count,
        "empty_output_rate": empty_count / count,
        "suspected_repetition_count": repetition_count,
        "suspected_repetition_rate": repetition_count / count,
        "mean_token_count": _mean(
            [float(item["token_count"]) for item in examples]
        ),
        "mean_unique_token_ratio": _mean(
            [float(item["unique_token_ratio"]) for item in examples]
        ),
        "mean_distinct_ngram_ratio": _mean(
            [float(value) for value in distinct_values]
        ),
        "mean_repeated_ngram_rate": _mean(
            [float(item["repeated_ngram_rate"]) for item in examples]
        ),
        "repeat_rate_threshold": repeat_rate_threshold,
    }


def build_report(
    evaluation: dict[str, Any],
    *,
    input_sha256: str,
    ngram_size: int = 3,
    repeat_rate_threshold: float = 0.35,
    max_ngram_repetitions: int = 3,
) -> dict[str, Any]:
    """Convert an evaluator report into transparent repetition diagnostics."""
    if not isinstance(evaluation, dict):
        raise TypeError("evaluation report must be a JSON object")
    results = evaluation.get("results")
    if not isinstance(results, list):
        raise ValueError("evaluation report must contain a results array")

    per_example: list[dict[str, Any]] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for position, result in enumerate(results):
        if not isinstance(result, dict):
            raise ValueError(f"results[{position}] must be a JSON object")
        prediction = result.get("prediction")
        if not isinstance(prediction, str):
            raise ValueError(
                f"results[{position}].prediction must be a string"
            )
        metrics = analyze_prediction(
            prediction,
            ngram_size=ngram_size,
            repeat_rate_threshold=repeat_rate_threshold,
            max_ngram_repetitions=max_ngram_repetitions,
        )
        item = {
            "index": result.get("index", position),
            "category": str(result.get("category", "uncategorized")),
            **metrics,
        }
        per_example.append(item)
        by_category[item["category"]].append(item)

    return {
        "diagnostic": "decoded-output-repetition",
        "input_sha256": input_sha256,
        "model": evaluation.get("model", {}),
        "evaluation": evaluation.get("evaluation", {}),
        "configuration": {
            "tokenization": "Unicode word/punctuation tokens from decoded text",
            "ngram_size": ngram_size,
            "repeat_rate_threshold": repeat_rate_threshold,
            "max_ngram_repetitions": max_ngram_repetitions,
            "flag_rule": (
                "non-empty output with repeated_ngram_rate at or above the "
                "threshold, or any n-gram occurring at least "
                f"{max_ngram_repetitions} times"
            ),
        },
        "summary": summarize_examples(
            per_example,
            repeat_rate_threshold=repeat_rate_threshold,
        ),
        "by_category": {
            category: summarize_examples(
                items,
                repeat_rate_threshold=repeat_rate_threshold,
            )
            for category, items in sorted(by_category.items())
        },
        "results": per_example,
        "limitations": [
            "These are lexical diagnostics over decoded output, not model-token metrics.",
            "Repeated n-grams can be intentional in short answers; flags are heuristic.",
            "Diversity does not establish factual correctness, instruction following, or safety.",
        ],
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\\n")
            handle.flush()
        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Measure repetition in decoded MiniGPT evaluation outputs."
    )
    parser.add_argument("evaluation_report", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/repetition-diagnostics.json"),
    )
    parser.add_argument("--ngram-size", type=int, default=3)
    parser.add_argument("--repeat-rate-threshold", type=float, default=0.35)
    parser.add_argument("--max-ngram-repetitions", type=int, default=3)
    args = parser.parse_args()

    input_path = args.evaluation_report.expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"evaluation report does not exist: {input_path}")
    try:
        evaluation = json.loads(input_path.read_text(encoding="utf-8"))
        report = build_report(
            evaluation,
            input_sha256=_sha256_file(input_path),
            ngram_size=args.ngram_size,
            repeat_rate_threshold=args.repeat_rate_threshold,
            max_ngram_repetitions=args.max_ngram_repetitions,
        )
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    output_path = args.output.expanduser().resolve()
    _write_json_atomic(output_path, report)
    summary = report["summary"]
    print(
        f"Repetition diagnostics: {summary['examples']} examples; "
        f"{summary['suspected_repetition_count']} flagged "
        f"({summary['suspected_repetition_rate']:.1%}); "
        f"mean repeated {args.ngram_size}-gram rate "
        f"{summary['mean_repeated_ngram_rate'] or 0.0:.3f}; "
        f"report -> {output_path}"
    )


if __name__ == "__main__":
    main()
