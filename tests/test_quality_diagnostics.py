import json

import pytest

from scripts.quality_diagnostics import (
    analyze_prediction,
    build_report,
    summarize_examples,
)


def test_analyze_prediction_detects_repeated_phrase_loop():
    metrics = analyze_prediction("the cat sat the cat sat the cat sat")
    assert metrics["token_count"] == 9
    assert metrics["unique_token_ratio"] == pytest.approx(3 / 9)
    assert metrics["ngram_count"] == 7
    assert metrics["repeated_ngram_rate"] > 0.5
    assert metrics["max_ngram_occurrences"] == 3
    assert metrics["suspected_repetition"] is True


def test_analyze_prediction_handles_short_and_empty_outputs():
    short = analyze_prediction("Hello there")
    empty = analyze_prediction("  ")
    assert short["ngram_count"] == 0
    assert short["distinct_ngram_ratio"] is None
    assert short["repeated_ngram_rate"] == 0.0
    assert short["suspected_repetition"] is False
    assert empty["empty_output"] is True
    assert empty["token_count"] == 0
    assert empty["unique_token_ratio"] == 0.0


def test_analyze_prediction_validates_arguments():
    with pytest.raises(ValueError, match="ngram_size"):
        analyze_prediction("hello", ngram_size=0)
    with pytest.raises(ValueError, match="repeat_rate_threshold"):
        analyze_prediction("hello", repeat_rate_threshold=1.5)
    with pytest.raises(ValueError, match="max_ngram_repetitions"):
        analyze_prediction("hello", max_ngram_repetitions=1)


def test_build_report_preserves_model_and_evaluation_metadata():
    evaluation = {
        "model": {"checkpoint_step": 123, "training_method": "assistant_only_sft"},
        "evaluation": {"coverage": 1.0, "overall": {"token_f1": 0.2}},
        "results": [
            {"index": 4, "category": "coding", "prediction": "return x"},
            {
                "index": 5,
                "category": "coding",
                "prediction": "a b c a b c a b c",
            },
            {"index": 6, "category": "math", "prediction": ""},
        ],
    }
    report = build_report(
        evaluation,
        input_sha256="abc123",
    )
    assert report["model"] == evaluation["model"]
    assert report["evaluation"] == evaluation["evaluation"]
    assert report["input_sha256"] == "abc123"
    assert report["summary"]["examples"] == 3
    assert report["summary"]["empty_outputs"] == 1
    assert report["summary"]["suspected_repetition_count"] == 1
    assert report["by_category"]["coding"]["examples"] == 2
    assert report["by_category"]["math"]["empty_outputs"] == 1
    assert len(report["results"]) == 3


def test_build_report_rejects_missing_prediction_payload():
    with pytest.raises(ValueError, match="results array"):
        build_report({}, input_sha256="abc")
    with pytest.raises(ValueError, match=r"results\[0\].prediction"):
        build_report({"results": [{"prediction": None}]}, input_sha256="abc")


def test_summary_handles_no_examples():
    summary = summarize_examples([], repeat_rate_threshold=0.35)
    assert summary["examples"] == 0
    assert summary["mean_repeated_ngram_rate"] is None
