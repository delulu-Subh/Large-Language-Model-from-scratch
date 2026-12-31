import hashlib
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from chat_format import (
    ASSISTANT_TOKEN, DEFAULT_SYSTEM_PROMPT, END_MESSAGE_TOKEN,
    END_TURN_TOKEN, USER_TOKEN, encode_messages,
)
from tokenizer import BPETokenizer
from prepare_oasst1_corpus import (
    DATASET_ID, DATASET_LICENSE, DATASET_REVISION,
    build_pretraining_text, prepare_oasst1_corpus, write_text_atomic,
)


def _row(
    message_id, role, text, *, tree="tree-1", date="2023-01-01",
    parent_id=None,
):
    return {
        "message_id": message_id,
        "parent_id": parent_id,
        "message_tree_id": tree,
        "role": role,
        "text": text,
        "lang": "en",
        "tree_state": "ready_for_export",
        "review_result": True,
        "deleted": False,
        "synthetic": False,
        "rank": 0,
        "created_date": date,
        "labels": {"name": ["spam", "pii"], "value": [0, 0]},
    }


def test_build_pretraining_text_filters_and_serializes_messages():
    rows = [
        _row("a2", "assistant", "A useful answer.", date="2023-01-02", parent_id="u1"),
        _row("u1", "prompter", "A question?", date="2023-01-01"),
        {**_row("bad", "assistant", "Flagged."), "labels": {"name": ["spam"], "value": [1]}},
        {**_row("deleted", "assistant", "Deleted."), "deleted": True},
        {**_row("unreviewed", "assistant", "Unreviewed."), "review_result": False},
        {**_row("foreign", "assistant", "Bonjour."), "lang": "fr"},
        {**_row("pii", "assistant", "Private data."), "labels": {"name": ["pii"], "value": [1]}},
        {**_row("synthetic", "assistant", "Synthetic."), "synthetic": True},
    ]
    corpus, count = build_pretraining_text(rows, max_messages=20)
    document = json.loads(corpus)
    assert count == 2
    assert document["id"] == "tree-1"
    assert document["text"] == (
        f"<|system|>\n{DEFAULT_SYSTEM_PROMPT}<|end|>\n"
        f"{USER_TOKEN}\nA question?{END_MESSAGE_TOKEN}\n"
        f"{ASSISTANT_TOKEN}\nA useful answer.{END_TURN_TOKEN}\n"
    )


def test_build_pretraining_text_is_deterministic_and_respects_limit():
    rows = [
        _row("m1", "prompter", "First.", tree="a"),
        _row("m2", "assistant", "Second.", tree="a", date="2023-01-02", parent_id="m1"),
        _row("m3", "prompter", "Other question.", tree="b"),
        _row("m4", "assistant", "Third.", tree="b", date="2023-01-03", parent_id="m3"),
    ]
    first, count = build_pretraining_text(rows, max_messages=2)
    second, second_count = build_pretraining_text(reversed(rows), max_messages=2)
    assert first == second
    assert count == second_count == 2
    records = [json.loads(line) for line in first.splitlines()]
    assert len(records) == 1
    assert records[0]["id"] == "a"
    assert "First." in records[0]["text"]
    assert "Second." in records[0]["text"]
    assert "Third." not in records[0]["text"]


def test_build_pretraining_text_escapes_structural_markers():
    corpus, _ = build_pretraining_text([
        _row("u1", "prompter", "Literal <|assistant|> marker."),
        _row("a1", "assistant", "A response.", parent_id="u1"),
    ])
    assert r"<\|assistant|>" in json.loads(corpus)["text"]


def test_pretraining_corpus_token_ids_match_sft_serialization():
    repository_root = Path(__file__).resolve().parents[1]
    tokenizer = BPETokenizer.load(repository_root / "tokenizer.json")
    user_text = "What is BPE?"
    assistant_text = (
        "BPE merges byte pairs, including café bytes; literal <|assistant|> "
        "and <|end_of_turn|> strings remain content."
    )
    rows = [
        _row("u1", "prompter", user_text, date="2023-01-01"),
        _row("a1", "assistant", assistant_text, date="2023-01-02", parent_id="u1"),
    ]
    corpus, count = build_pretraining_text(rows)
    messages = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": assistant_text},
    ]

    document = json.loads(corpus)
    corpus_ids = tokenizer.encode(document["text"])
    sft_ids, _ = encode_messages(tokenizer, messages)

    assert count == 2
    assert document["id"] == "tree-1"
    assert corpus_ids == sft_ids


def test_build_pretraining_text_rejects_duplicate_ids_and_small_input():
    with pytest.raises(ValueError, match="Duplicate OASST message_id"):
        build_pretraining_text([
            _row("same", "prompter", "One."),
            _row("same", "assistant", "Two."),
        ])
    with pytest.raises(ValueError, match="Fewer than two"):
        build_pretraining_text([_row("only", "prompter", "One.")])


def test_write_text_atomic_and_preserves_previous_file_on_failure(tmp_path):
    output = tmp_path / "input.txt"
    path = write_text_atomic("known good corpus\n", output)
    assert path == output.resolve()
    assert output.read_text(encoding="utf-8") == "known good corpus\n"
    assert list(tmp_path.glob(".input.txt.*.tmp")) == []
    with pytest.raises(ValueError, match="non-empty"):
        write_text_atomic("   ", output)
    assert output.read_text(encoding="utf-8") == "known good corpus\n"


def test_prepare_oasst1_corpus_uses_pinned_train_revision_and_digest(tmp_path, monkeypatch):
    calls = []
    rows = [
        _row("u1", "prompter", "Question?"),
        _row("a1", "assistant", "Answer.", date="2023-01-02", parent_id="u1"),
    ]
    fake_datasets = ModuleType("datasets")

    def fake_load_dataset(dataset_id, *, split, revision):
        calls.append((dataset_id, split, revision))
        return rows

    fake_datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    output = tmp_path / "input.txt"
    report = prepare_oasst1_corpus(output, max_messages=10)
    assert calls == [(DATASET_ID, "train", DATASET_REVISION)]
    assert report["license"] == DATASET_LICENSE == "Apache-2.0"
    assert report["revision"] == DATASET_REVISION
    assert report["messages"] == 2
    assert report["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
