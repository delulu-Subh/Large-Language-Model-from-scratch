"""Acceptance thresholds for MiniGPT's held-out assistant evaluation.

The gate rejects obvious decoding degeneration and weak evaluation coverage.
It is not a substitute for factuality, instruction-following, safety, or human
review of generated responses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

DEFAULT_LIMITS: dict[str, float | int] = {
    "minimum_examples": 50,
    "minimum_coverage": 0.95,
    "maximum_empty_output_rate": 0.01,
    "maximum_suspected_repetition_rate": 0.35,
    "maximum_mean_repeated_ngram_rate": 0.25,
    "minimum_mean_unique_token_ratio": 0.50,
}


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_quality_gate(
    evaluation: dict[str, Any],
    repetition: dict[str, Any],
    *,
    evaluation_sha256: str,
    limits: dict[str, float | int] | None = None,
) -> dict[str, Any]:
    """Build auditable pass/fail checks from the exact held-out artifacts."""
    if not isinstance(evaluation, dict):
        raise TypeError("evaluation report must be a JSON object")
    if not isinstance(repetition, dict):
        raise TypeError("repetition report must be a JSON object")
    if not isinstance(evaluation_sha256, str) or not evaluation_sha256:
        raise ValueError("evaluation_sha256 must be a non-empty string")

    selected_limits = dict(DEFAULT_LIMITS)
    if limits is not None:
        if not isinstance(limits, dict):
            raise TypeError("limits must be a mapping")
        unknown = set(limits) - set(DEFAULT_LIMITS)
        if unknown:
            raise ValueError(f"unknown quality-gate limits: {sorted(unknown)}")
        selected_limits.update(limits)

    model = evaluation.get("model")
    details = evaluation.get("evaluation")
    predictions = evaluation.get("results")
    summary = repetition.get("summary")
    repetition_model = repetition.get("model")
    if not isinstance(model, dict):
        raise ValueError("evaluation report must contain model metadata")
    if not isinstance(details, dict):
        raise ValueError("evaluation report must contain evaluation metadata")
    if not isinstance(predictions, list):
        raise ValueError("evaluation report must contain a results array")
    if not isinstance(summary, dict):
        raise ValueError("repetition report must contain a summary")
    if not isinstance(repetition_model, dict):
        raise ValueError("repetition report must contain model metadata")
    if repetition.get("input_sha256") != evaluation_sha256:
        raise ValueError("repetition report does not belong to this evaluation report")

    for field in ("checkpoint_sha256", "tokenizer_sha256"):
        if model.get(field) != repetition_model.get(field):
            raise ValueError(
                f"repetition report {field} does not match the evaluation report"
            )

    example_count = details.get("examples")
    coverage = details.get("coverage")
    diagnostic_count = summary.get("examples")
    if type(example_count) is not int or example_count < 0:
        raise ValueError("evaluation.example count must be a non-negative integer")
    if type(diagnostic_count) is not int or diagnostic_count != example_count:
        raise ValueError(
            "repetition diagnostic example count does not match evaluation results"
        )
    if len(predictions) != example_count:
        raise ValueError("evaluation.results length does not match evaluation.examples")

    observed = {
        "examples": example_count,
        "coverage": coverage,
        "empty_output_rate": summary.get("empty_output_rate"),
        "suspected_repetition_rate": summary.get("suspected_repetition_rate"),
        "mean_repeated_ngram_rate": summary.get("mean_repeated_ngram_rate"),
        "mean_unique_token_ratio": summary.get("mean_unique_token_ratio"),
        "tokenizer_fingerprint_verified": model.get("tokenizer_fingerprint_verified"),
    }
    checks: list[dict[str, Any]] = []

    def add_check(name: str, value: Any, operator: str, limit: float | int | bool) -> None:
        valid = (
            _finite_number(value)
            if operator in {"at_least", "at_most"}
            else isinstance(value, bool)
        )
        passed = False
        if valid:
            if operator == "at_least":
                passed = float(value) >= float(limit)
            elif operator == "at_most":
                passed = float(value) <= float(limit)
            elif operator == "is_true":
                passed = value is True
            else:
                raise ValueError(f"unsupported quality gate operator: {operator}")
        checks.append({
            "name": name,
            "observed": value,
            "operator": operator,
            "limit": limit,
            "passed": passed,
        })

    add_check("held_out_example_count", example_count, "at_least", selected_limits["minimum_examples"])
    add_check("held_out_coverage", coverage, "at_least", selected_limits["minimum_coverage"])
    add_check("empty_output_rate", observed["empty_output_rate"], "at_most", selected_limits["maximum_empty_output_rate"])
    add_check("suspected_repetition_rate", observed["suspected_repetition_rate"], "at_most", selected_limits["maximum_suspected_repetition_rate"])
    add_check("mean_repeated_ngram_rate", observed["mean_repeated_ngram_rate"], "at_most", selected_limits["maximum_mean_repeated_ngram_rate"])
    add_check("mean_unique_token_ratio", observed["mean_unique_token_ratio"], "at_least", selected_limits["minimum_mean_unique_token_ratio"])
    add_check("tokenizer_fingerprint_verified", observed["tokenizer_fingerprint_verified"], "is_true", True)

    passed = all(item["passed"] for item in checks)
    return {
        "gate": "held-out-assistant-quality",
        "status": "pass" if passed else "fail",
        "passed": passed,
        "evaluation_sha256": evaluation_sha256,
        "model": model,
        "observed": observed,
        "limits": selected_limits,
        "checks": checks,
        "limitations": [
            "Passing this gate does not establish factual correctness or reasoning ability.",
            "Lexical diversity and repetition thresholds are heuristics, not human quality judgments.",
            "Generated responses still require manual review for relevance, instruction following, factuality, safety, and coherence.",
        ],
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=f".{path.name}.", suffix=".tmp", delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary_path.replace(path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Apply transparent minimum-quality checks to MiniGPT held-out artifacts."
    )
    parser.add_argument("--evaluation-report", type=Path, required=True)
    parser.add_argument("--repetition-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/quality-gate.json"))
    args = parser.parse_args()

    evaluation_path = args.evaluation_report.expanduser().resolve()
    repetition_path = args.repetition_report.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not evaluation_path.is_file():
        parser.error(f"evaluation report does not exist: {evaluation_path}")
    if not repetition_path.is_file():
        parser.error(f"repetition report does not exist: {repetition_path}")
    if output_path in {evaluation_path, repetition_path}:
        parser.error("output path must differ from both input report paths")

    try:
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        repetition = json.loads(repetition_path.read_text(encoding="utf-8"))
        report = build_quality_gate(
            evaluation, repetition, evaluation_sha256=_sha256_file(evaluation_path)
        )
        _write_json_atomic(output_path, report)
    except (OSError, json.JSONDecodeError, TypeError, ValueError) as exc:
        parser.error(str(exc))

    for check in report["checks"]:
        state = "PASS" if check["passed"] else "FAIL"
        print(
            f"[{state}] {check['name']}: observed={check['observed']!r}, "
            f"rule={check['operator']} {check['limit']!r}"
        )
    print(f"Quality gate: {report['status'].upper()} -> {output_path}")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
