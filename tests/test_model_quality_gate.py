import pytest

from scripts.model_quality_gate import build_quality_gate


def _reports():
    evaluation = {
        "model": {
            "checkpoint_sha256": "checkpoint-hash",
            "tokenizer_sha256": "tokenizer-hash",
            "parameters": 11_612_160,
            "checkpoint_step": 5000,
            "tokenizer_fingerprint_verified": True,
        },
        "evaluation": {"examples": 100, "coverage": 0.98, "overall": {"token_f1": 0.2}},
        "results": [{"prediction": f"answer number {index}"} for index in range(100)],
    }
    repetition = {
        "input_sha256": "evaluation-hash",
        "model": {
            "checkpoint_sha256": "checkpoint-hash",
            "tokenizer_sha256": "tokenizer-hash",
        },
        "summary": {
            "examples": 100,
            "empty_output_rate": 0.0,
            "suspected_repetition_rate": 0.10,
            "mean_repeated_ngram_rate": 0.08,
            "mean_unique_token_ratio": 0.82,
        },
    }
    return evaluation, repetition


def test_quality_gate_passes_for_covered_non_degenerate_evaluation():
    evaluation, repetition = _reports()
    report = build_quality_gate(evaluation, repetition, evaluation_sha256="evaluation-hash")
    assert report["status"] == "pass"
    assert report["passed"] is True
    assert all(check["passed"] for check in report["checks"])


@pytest.mark.parametrize(
    ("summary_key", "summary_value", "check_name"),
    [
        ("empty_output_rate", 0.02, "empty_output_rate"),
        ("suspected_repetition_rate", 0.60, "suspected_repetition_rate"),
        ("mean_repeated_ngram_rate", 0.40, "mean_repeated_ngram_rate"),
        ("mean_unique_token_ratio", 0.30, "mean_unique_token_ratio"),
    ],
)
def test_quality_gate_rejects_degenerate_outputs(summary_key, summary_value, check_name):
    evaluation, repetition = _reports()
    repetition["summary"][summary_key] = summary_value
    report = build_quality_gate(evaluation, repetition, evaluation_sha256="evaluation-hash")
    assert report["status"] == "fail"
    assert next(check for check in report["checks"] if check["name"] == check_name)["passed"] is False


def test_quality_gate_rejects_insufficient_coverage_and_examples():
    evaluation, repetition = _reports()
    evaluation["evaluation"]["coverage"] = 0.80
    evaluation["evaluation"]["examples"] = 40
    evaluation["results"] = evaluation["results"][:40]
    repetition["summary"]["examples"] = 40
    report = build_quality_gate(evaluation, repetition, evaluation_sha256="evaluation-hash")
    failed = {check["name"] for check in report["checks"] if not check["passed"]}
    assert "held_out_coverage" in failed
    assert "held_out_example_count" in failed


def test_quality_gate_rejects_unverified_tokenizer_pair():
    evaluation, repetition = _reports()
    evaluation["model"]["tokenizer_fingerprint_verified"] = False
    report = build_quality_gate(evaluation, repetition, evaluation_sha256="evaluation-hash")
    assert next(check for check in report["checks"] if check["name"] == "tokenizer_fingerprint_verified")["passed"] is False


def test_quality_gate_binds_repetition_report_to_exact_evaluation():
    evaluation, repetition = _reports()
    repetition["input_sha256"] = "another-evaluation"
    with pytest.raises(ValueError, match="does not belong"):
        build_quality_gate(evaluation, repetition, evaluation_sha256="evaluation-hash")


def test_quality_gate_rejects_mismatched_model_artifacts():
    evaluation, repetition = _reports()
    repetition["model"]["checkpoint_sha256"] = "another-checkpoint"
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        build_quality_gate(evaluation, repetition, evaluation_sha256="evaluation-hash")
