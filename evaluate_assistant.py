"""Reference-based evaluation harness for the local MiniGPT assistant.

Evaluation JSONL rows:
{"category":"explanation","messages":[{"role":"system","content":"..."},{"role":"user","content":"..."}],"reference":"Expected answer"}

This is a diagnostic harness, not a complete measure of assistant quality.
Reference-overlap metrics can penalize valid paraphrases and do not establish
factual correctness by themselves.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import torch

from chat import _trim_history, generate_reply
from chat_format import DEFAULT_SYSTEM_PROMPT, validate_messages
from checkpoint_utils import (
    load_model_checkpoint,
    sha256_file,
    validate_tokenizer_checkpoint,
)
from tokenizer import BPETokenizer


_TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalize case and whitespace for a conservative exact-match score."""
    return " ".join(text.casefold().split())


def tokenize_for_metrics(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.casefold())


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_text(prediction) == normalize_text(reference))


def token_f1(prediction: str, reference: str) -> float:
    predicted = Counter(tokenize_for_metrics(prediction))
    expected = Counter(tokenize_for_metrics(reference))
    if not predicted or not expected:
        return float(predicted == expected)
    overlap = sum((predicted & expected).values())
    precision = overlap / sum(predicted.values())
    recall = overlap / sum(expected.values())
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def rouge_l_f1(prediction: str, reference: str) -> float:
    """Compute ROUGE-L F1 using token-level longest common subsequence."""
    predicted = tokenize_for_metrics(prediction)
    expected = tokenize_for_metrics(reference)
    if not predicted or not expected:
        return float(predicted == expected)

    if len(expected) > len(predicted):
        predicted, expected = expected, predicted
    previous = [0] * (len(expected) + 1)
    for token in predicted:
        current = [0]
        for index, other in enumerate(expected, start=1):
            if token == other:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current

    lcs = previous[-1]
    precision = lcs / len(predicted)
    recall = lcs / len(expected)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def score_response(prediction: str, reference: str) -> dict[str, float]:
    return {
        "exact_match": exact_match(prediction, reference),
        "token_f1": token_f1(prediction, reference),
        "rouge_l_f1": rouge_l_f1(prediction, reference),
    }


def read_evaluation_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Evaluation dataset not found: {source}")

    examples: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on {source}:{line_number}: {exc.msg}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(f"{source}:{line_number} must be a JSON object")
            if not isinstance(record.get("reference"), str) or not record["reference"].strip():
                raise ValueError(
                    f"{source}:{line_number} needs a non-empty reference string"
                )
            if not isinstance(record.get("messages"), list):
                raise ValueError(
                    f"{source}:{line_number} needs a messages array"
                )
            messages = validate_messages(record["messages"])
            if messages[-1]["role"] != "user":
                raise ValueError(
                    f"{source}:{line_number} must end with a user message"
                )
            record["messages"] = messages
            record["category"] = str(record.get("category") or "uncategorized")
            examples.append(record)

    if not examples:
        raise ValueError("Evaluation dataset contains no examples")
    return examples


def validate_report_output_path(
    output_path: str | Path,
    *,
    checkpoint_path: str | Path,
    tokenizer_path: str | Path,
    dataset_path: str | Path,
) -> Path:
    """Prevent a report write from replacing any of its input artifacts."""
    output = Path(output_path).expanduser().resolve()
    if output.exists() and output.is_dir():
        raise ValueError("output must be a file path, not an existing directory")

    protected_inputs = {
        "checkpoint": checkpoint_path,
        "tokenizer": tokenizer_path,
        "dataset": dataset_path,
    }
    normalized_output = os.path.normcase(str(output))
    for input_name, input_value in protected_inputs.items():
        input_path = os.path.normcase(
            str(Path(input_value).expanduser().resolve())
        )
        if normalized_output == input_path:
            raise ValueError(
                f"output path must be different from the {input_name} path"
            )
    return output


def write_report_atomic(
    report: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Write a JSON report without replacing the previous file on failure."""
    destination = Path(output_path).expanduser().resolve()
    if destination.exists() and destination.is_dir():
        raise ValueError("output must be a file path, not an existing directory")

    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{uuid.uuid4().hex}.tmp"
    )
    try:
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()

    return destination


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {"exact_match": 0.0, "token_f1": 0.0, "rouge_l_f1": 0.0}
    keys = ("exact_match", "token_f1", "rouge_l_f1")
    return {
        key: sum(row["scores"][key] for row in rows) / len(rows)
        for key in keys
    }


def evaluate(
    checkpoint_path: str,
    tokenizer_path: str,
    dataset_path: str,
    *,
    device: str | None = None,
    max_new_tokens: int = 128,
) -> dict[str, Any]:
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")

    resolved_device = torch.device(
        device or (
            "cuda" if torch.cuda.is_available()
            else "mps" if torch.backends.mps.is_available()
            else "cpu"
        )
    )
    model, checkpoint = load_model_checkpoint(checkpoint_path, resolved_device)
    tokenizer = BPETokenizer.load(tokenizer_path)
    fingerprint_verified = validate_tokenizer_checkpoint(
        tokenizer_path, checkpoint
    )
    if len(tokenizer) != model.config.vocab_size:
        raise ValueError(
            f"Tokenizer vocabulary ({len(tokenizer)}) does not match model "
            f"vocabulary ({model.config.vocab_size})"
        )

    examples = read_evaluation_jsonl(dataset_path)
    results: list[dict[str, Any]] = []
    skipped_examples: list[dict[str, Any]] = []
    categories: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for index, example in enumerate(examples):
        messages = list(example["messages"])
        if messages[0]["role"] != "system":
            messages.insert(0, {
                "role": "system",
                "content": DEFAULT_SYSTEM_PROMPT,
            })
        try:
            context = _trim_history(
                messages, tokenizer, model.config.block_size, max_new_tokens
            )
        except ValueError as exc:
            reason = str(exc)
            if not (
                "system instructions and latest user message" in reason
                or "system instructions and latest user message exceed" in reason
            ):
                raise
            skipped_examples.append({
                "index": index,
                "category": example["category"],
                "reason": reason,
            })
            continue
        prediction = generate_reply(
            model,
            tokenizer,
            context,
            max_new_tokens=max_new_tokens,
            temperature=1.0,
            top_k=1,
            top_p=1.0,
            greedy=True,
        )
        scores = score_response(prediction, example["reference"])
        row = {
            "index": index,
            "category": example["category"],
            "messages": example["messages"],
            "reference": example["reference"],
            "prediction": prediction,
            "scores": scores,
        }
        results.append(row)
        categories[example["category"]].append(row)

    if not results:
        raise ValueError(
            "No evaluation examples fit the model context window; "
            "shorten or filter the evaluation prompts."
        )

    return {
        "model": {
            "name": "MiniGPT",
            "checkpoint": str(Path(checkpoint_path)),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "tokenizer": str(Path(tokenizer_path)),
            "tokenizer_sha256": sha256_file(tokenizer_path),
            "device": str(resolved_device),
            "parameters": model.num_parameters(),
            "checkpoint_step": checkpoint.get("step"),
            "validation_loss": checkpoint.get("val_loss"),
            "tokenizer_fingerprint_verified": fingerprint_verified,
        },
        "evaluation": {
            "dataset": str(Path(dataset_path)),
            "dataset_sha256": sha256_file(dataset_path),
            "input_examples": len(examples),
            "examples": len(results),
            "skipped_examples": len(skipped_examples),
            "coverage": len(results) / len(examples),
            "decoding": {
                "strategy": "greedy_argmax",
                "temperature": 1.0,
                "top_k": 1,
                "top_p": 1.0,
                "max_new_tokens": max_new_tokens,
            },
            "overall": _aggregate(results),
            "by_category": {
                category: {
                    "examples": len(rows),
                    **_aggregate(rows),
                }
                for category, rows in sorted(categories.items())
            },
        },
        "results": results,
        "skipped": skipped_examples,
        "metric_limitations": [
            "Exact match is sensitive to wording and formatting.",
            "Token F1 and ROUGE-L measure reference overlap, not factual correctness.",
            "Prompts that cannot fit the model context are listed as skipped; coverage is reported separately.",
            "Review individual outputs and use separate factuality, safety, and coding tests.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate a locally trained MiniGPT assistant checkpoint"
    )
    parser.add_argument("--checkpoint", default="artifacts/minigpt-sft.pt")
    parser.add_argument("--tokenizer", default="tokenizer.json")
    parser.add_argument("--dataset", default="data/evaluation/test.jsonl")
    parser.add_argument("--output", default="artifacts/evaluation-report.json")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output = validate_report_output_path(
        args.output,
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer,
        dataset_path=args.dataset,
    )
    report = evaluate(
        args.checkpoint,
        args.tokenizer,
        args.dataset,
        device=args.device,
        max_new_tokens=args.max_new_tokens,
    )
    write_report_atomic(report, output)
    print(json.dumps(report["evaluation"], indent=2, ensure_ascii=False))
    print(f"Detailed results saved to {output}")


if __name__ == "__main__":
    main()
