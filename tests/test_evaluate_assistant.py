import json

import pytest

from evaluate_assistant import (
    exact_match,
    read_evaluation_jsonl,
    rouge_l_f1,
    score_response,
    token_f1,
)


def test_exact_match_normalizes_case_and_whitespace():
    assert exact_match("  HELLO\nWorld ", "hello world") == 1.0
    assert exact_match("hello, world", "hello world") == 0.0


def test_token_f1_handles_partial_overlap_and_empty_values():
    assert token_f1("the cat sat", "the cat") > 0.7
    assert token_f1("", "") == 1.0
    assert token_f1("cat", "dog") == 0.0


def test_rouge_l_rewards_ordered_overlap():
    assert rouge_l_f1("the cat sat on mat", "the cat sat") > 0.7
    assert rouge_l_f1("cat dog", "dog cat") < 1.0
    assert rouge_l_f1("", "") == 1.0


def test_score_response_returns_all_reference_metrics():
    scores = score_response("Paris is the capital.", "Paris is the capital.")
    assert scores == {
        "exact_match": 1.0,
        "token_f1": 1.0,
        "rouge_l_f1": 1.0,
    }


def test_read_evaluation_jsonl_validates_prompt_and_reference(tmp_path):
    path = tmp_path / "test.jsonl"
    path.write_text(
        json.dumps({
            "category": "factual",
            "messages": [{"role": "user", "content": "Capital of France?"}],
            "reference": "Paris.",
        }) + "\n",
        encoding="utf-8",
    )
    records = read_evaluation_jsonl(path)
    assert len(records) == 1
    assert records[0]["category"] == "factual"
    assert records[0]["messages"][-1]["role"] == "user"


def test_read_evaluation_jsonl_rejects_assistant_ending_prompt(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps({
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ],
            "reference": "Hello",
        }),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="end with a user message"):
        read_evaluation_jsonl(path)
