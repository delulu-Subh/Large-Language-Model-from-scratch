import json

import pytest

from evaluate_assistant import (
    validate_report_output_path,
    exact_match,
    read_evaluation_jsonl,
    rouge_l_f1,
    score_response,
    token_f1,
    write_report_atomic,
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



def test_evaluation_runs_against_a_local_checkpoint(tmp_path):
    import torch

    from evaluate_assistant import evaluate
    from model import GPT, GPTConfig
    from tokenizer import BPETokenizer

    corpus = (
        "The capital of France is Paris. "
        "A list is an ordered mutable collection. "
        "A dictionary stores key and value pairs. "
    ) * 30
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    config = GPTConfig(
        vocab_size=len(tokenizer),
        block_size=512,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config)
    checkpoint_path = tmp_path / "base.pt"
    torch.save({
        "step": 1,
        "val_loss": 6.0,
        "model": model.state_dict(),
        "config": {
            "vocab_size": config.vocab_size,
            "block_size": config.block_size,
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "dropout": config.dropout,
            "bias": config.bias,
        },
    }, checkpoint_path)

    dataset_path = tmp_path / "evaluation.jsonl"
    rows = [
        {
            "category": "long_input",
            "messages": [{
                "role": "user",
                "content": "Please carefully analyze this long input. " * 300,
            }],
            "reference": "A response to a long input.",
        },
        {
            "category": "factual",
            "messages": [{"role": "user", "content": "What is the capital of France?"}],
            "reference": "Paris.",
        },
        {
            "category": "definitions",
            "messages": [{"role": "user", "content": "What is a list?"}],
            "reference": "An ordered mutable collection.",
        },
    ]
    dataset_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )

    report = evaluate(
        str(checkpoint_path),
        str(tokenizer_path),
        str(dataset_path),
        device="cpu",
        max_new_tokens=2,
    )

    from checkpoint_utils import sha256_file

    assert report["model"]["parameters"] == model.num_parameters()
    assert report["model"]["checkpoint_sha256"] == sha256_file(checkpoint_path)
    assert report["model"]["tokenizer_sha256"] == sha256_file(tokenizer_path)
    assert report["evaluation"]["dataset_sha256"] == sha256_file(dataset_path)
    assert report["evaluation"]["input_examples"] == 3
    assert report["evaluation"]["examples"] == 2
    assert report["evaluation"]["skipped_examples"] == 1
    assert report["evaluation"]["coverage"] == pytest.approx(2 / 3)
    assert report["evaluation"]["decoding"]["strategy"] == "greedy_argmax"
    assert set(report["evaluation"]["by_category"]) == {"factual", "definitions"}
    assert len(report["results"]) == 2
    assert report["skipped"][0]["index"] == 0
    assert report["skipped"][0]["category"] == "long_input"
    assert "context window" in report["skipped"][0]["reason"]
    assert all(
        set(row["scores"]) == {"exact_match", "token_f1", "rouge_l_f1"}
        for row in report["results"]
    )



@pytest.mark.parametrize("input_field", ["checkpoint", "tokenizer", "dataset"])
def test_evaluation_report_rejects_output_that_would_overwrite_input(
    tmp_path, input_field
):
    inputs = {
        "checkpoint": tmp_path / "model.pt",
        "tokenizer": tmp_path / "tokenizer.json",
        "dataset": tmp_path / "evaluation.jsonl",
    }

    with pytest.raises(
        ValueError,
        match=f"output path must be different from the {input_field} path",
    ):
        validate_report_output_path(
            inputs[input_field],
            checkpoint_path=inputs["checkpoint"],
            tokenizer_path=inputs["tokenizer"],
            dataset_path=inputs["dataset"],
        )


def test_evaluation_report_rejects_existing_directory(tmp_path):
    with pytest.raises(ValueError, match="output must be a file path"):
        validate_report_output_path(
            tmp_path,
            checkpoint_path=tmp_path / "model.pt",
            tokenizer_path=tmp_path / "tokenizer.json",
            dataset_path=tmp_path / "evaluation.jsonl",
        )



def test_evaluation_report_write_is_atomic_and_replaces_previous_file(tmp_path):
    path = tmp_path / "evaluation-report.json"
    path.write_text('{"old": true}', encoding="utf-8")

    result = write_report_atomic({"new": "complete"}, path)

    assert result == path.resolve()
    assert json.loads(path.read_text(encoding="utf-8")) == {"new": "complete"}
    assert list(tmp_path.glob(".evaluation-report.json.*.tmp")) == []


def test_evaluation_report_write_failure_preserves_previous_report(
    tmp_path, monkeypatch
):
    import evaluate_assistant

    path = tmp_path / "evaluation-report.json"
    path.write_text('{"known_good": true}', encoding="utf-8")

    def fail_replace(source, destination):
        raise OSError("simulated disk replacement failure")

    monkeypatch.setattr(evaluate_assistant.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated disk replacement failure"):
        write_report_atomic({"new": "incomplete"}, path)

    assert json.loads(path.read_text(encoding="utf-8")) == {"known_good": True}
    assert list(tmp_path.glob(".evaluation-report.json.*.tmp")) == []
