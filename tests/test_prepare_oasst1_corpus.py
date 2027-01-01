import json
import hashlib
import sys
from pathlib import Path
from types import ModuleType

import pytest

from chat_format import (
    ASSISTANT_TOKEN, DEFAULT_SYSTEM_PROMPT, END_MESSAGE_TOKEN, END_TURN_TOKEN,
    SYSTEM_TOKEN, USER_TOKEN, encode_messages,
)
from tokenizer import BPETokenizer
from prepare_oasst1_corpus import (
    DATASET_ID, DATASET_LICENSE, DATASET_REVISION,
    build_pretraining_text,
    build_pretraining_documents,
    prepare_oasst1_corpus,
    write_documents_jsonl_atomic,
    write_text_atomic,
)


def _row(
    message_id, role, text, *, tree="tree-1", date="2023-01-01",
    parent=None, rank=0,
):
    return {
        "message_id": message_id,
        "parent_id": parent,
        "rank": rank,
        "message_tree_id": tree,
        "role": role,
        "text": text,
        "lang": "en",
        "tree_state": "ready_for_export",
        "review_result": True,
        "deleted": False,
        "synthetic": False,
        "created_date": date,
        "labels": {"name": ["spam", "pii"], "value": [0, 0]},
    }


def test_build_pretraining_text_filters_and_serializes_messages():
    rows = [
        _row("u1", "prompter", "A question?", date="2023-01-01"),
        _row("a2", "assistant", "A useful answer.", parent="u1", date="2023-01-02"),
        {**_row("bad", "assistant", "Flagged."), "labels": {"name": ["spam"], "value": [1]}},
        {**_row("deleted", "assistant", "Deleted."), "deleted": True},
        {**_row("unreviewed", "assistant", "Unreviewed."), "review_result": False},
        {**_row("foreign", "assistant", "Bonjour."), "lang": "fr"},
        {**_row("pii", "assistant", "Private data."), "labels": {"name": ["pii"], "value": [1]}},
        {**_row("synthetic", "assistant", "Synthetic."), "synthetic": True},
    ]
    corpus, count = build_pretraining_text(rows, max_messages=20)
    assert count == 2
    assert corpus == (
        f"{SYSTEM_TOKEN}\n{DEFAULT_SYSTEM_PROMPT}{END_MESSAGE_TOKEN}\n"
        f"{USER_TOKEN}\nA question?{END_MESSAGE_TOKEN}\n"
        f"{ASSISTANT_TOKEN}\nA useful answer.{END_TURN_TOKEN}\n"
    )


def test_build_pretraining_text_is_deterministic_and_respects_limit():
    rows = [
        _row("m3", "prompter", "Third.", tree="b", date="2023-01-01"),
        _row("m4", "assistant", "Fourth.", tree="b", parent="m3", date="2023-01-02"),
        _row("m2", "assistant", "Second.", tree="a", parent="m1", date="2023-01-02"),
        _row("m1", "prompter", "First.", tree="a", date="2023-01-01"),
    ]
    first, count = build_pretraining_text(rows, max_messages=2)
    second, second_count = build_pretraining_text(reversed(rows), max_messages=2)
    assert first == second
    assert count == second_count == 2
    assert "First." in first and "Second." in first and "Third." not in first


def test_build_pretraining_text_escapes_structural_markers():
    corpus, _ = build_pretraining_text([
        _row("u1", "prompter", "Literal <|assistant|> marker."),
        _row("a1", "assistant", "A response.", parent="u1"),
    ])
    assert r"<\|assistant|>" in corpus


def test_pretraining_corpus_token_ids_match_sft_serialization():
    repository_root = Path(__file__).resolve().parents[1]
    tokenizer = BPETokenizer.load(repository_root / "tokenizer.json")
    rows = [
        _row("u1", "prompter", "What is BPE?", date="2023-01-01"),
        _row(
            "a1",
            "assistant",
            "BPE merges byte pairs, including café bytes; literal <|assistant|> and <|end_of_turn|> strings remain content.",
            parent="u1",
            date="2023-01-02",
        ),
    ]
    corpus, count = build_pretraining_text(rows)
    messages = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": "What is BPE?"},
        {
            "role": "assistant",
            "content": "BPE merges byte pairs, including café bytes; literal <|assistant|> and <|end_of_turn|> strings remain content.",
        },
    ]

    corpus_ids = tokenizer.encode(corpus)
    sft_ids, _ = encode_messages(tokenizer, messages)

    assert count == 2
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
        _row("a1", "assistant", "Answer.", parent="u1", date="2023-01-02"),
    ]
    fake_datasets = ModuleType("datasets")

    def fake_load_dataset(dataset_id, *, split, revision):
        calls.append((dataset_id, split, revision))
        return rows

    fake_datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)
    output = tmp_path / "input.jsonl"
    report = prepare_oasst1_corpus(output, max_messages=10)
    assert calls == [(DATASET_ID, "train", DATASET_REVISION)]
    assert report["license"] == DATASET_LICENSE == "Apache-2.0"
    assert report["revision"] == DATASET_REVISION
    assert report["messages"] == 2
    assert report["documents"] == 1
    record = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert record["id"].startswith("oasst1:")
    assert "Question" in record["text"] or "Hello" in record["text"]
    assert report["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()


def test_build_pretraining_documents_keeps_message_trees_atomic():
    rows = [
        _row("a-u", "prompter", "Question A", tree="tree-A", date="2023-01-01"),
        _row("a-a", "assistant", "Answer A", tree="tree-A", parent="a-u", date="2023-01-02"),
        _row("b-u", "prompter", "Question B", tree="tree-B", date="2023-01-01"),
        _row("b-a", "assistant", "Answer B", tree="tree-B", parent="b-u", date="2023-01-02"),
    ]
    documents, message_count = build_pretraining_documents(rows, max_messages=2)

    assert message_count == 2
    assert len(documents) == 1
    assert documents[0]["id"] == "oasst1:tree-A:a-a"
    assert documents[0]["split_group_id"] == "tree-A"
    assert "Question A" in documents[0]["text"]
    assert "Answer A" in documents[0]["text"]
    assert "Question B" not in documents[0]["text"]


def test_pretraining_documents_keep_ranked_branches_separate_and_include_each_turn():
    rows = [
        _row("u1", "prompter", "Question", tree="branched", date="2023-01-01"),
        _row("a-good", "assistant", "Preferred answer", tree="branched", parent="u1", rank=0, date="2023-01-02"),
        _row("a-alt", "assistant", "Sibling alternative", tree="branched", parent="u1", rank=1, date="2023-01-02"),
        _row("u2", "prompter", "Follow-up", tree="branched", parent="a-good", rank=0, date="2023-01-03"),
        _row("a2", "assistant", "Follow-up answer", tree="branched", parent="u2", rank=0, date="2023-01-04"),
    ]

    documents, message_count = build_pretraining_documents(rows, max_messages=10)

    assert len(documents) == 2
    assert message_count == 6
    by_id = {document["id"]: document for document in documents}
    first = by_id["oasst1:branched:a-good"]
    followup = by_id["oasst1:branched:a2"]
    assert first["split_group_id"] == followup["split_group_id"] == "branched"
    assert "Question" in first["text"] and "Preferred answer" in first["text"]
    assert "Follow-up" not in first["text"]
    assert "Question" in followup["text"]
    assert "Preferred answer" in followup["text"] and "Follow-up answer" in followup["text"]
    assert "Sibling alternative" not in first["text"]
    assert "Sibling alternative" not in followup["text"]


def test_write_documents_jsonl_atomic_serializes_one_document_per_line(tmp_path):
    import json

    output = tmp_path / "input.jsonl"
    docs = [
        {
            "id": "doc-1",
            "text": "hello\\nworld 東京",
            "split_group_id": "tree-1",
        },
        {"id": "doc-2", "text": "second document"},
    ]
    path = write_documents_jsonl_atomic(docs, output)
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert records == docs


def test_write_documents_jsonl_rejects_duplicate_ids_without_replacing_existing(tmp_path):
    output = tmp_path / "input.jsonl"
    output.write_text('{"id":"previous","text":"known good"}\n', encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate pretraining document id"):
        write_documents_jsonl_atomic(
            [
                {"id": "same", "text": "one"},
                {"id": "same", "text": "two"},
            ],
            output,
        )

    assert output.read_text(encoding="utf-8") == '{"id":"previous","text":"known good"}\n'
