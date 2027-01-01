import hashlib
import json
import sys
from types import ModuleType

import pytest

from chat_format import DEFAULT_SYSTEM_PROMPT
from prepare_oasst1 import (
    DATASET_ID,
    DATASET_LICENSE,
    DATASET_REVISION,
    build_sft_examples,
    build_oasst1_evaluation_examples,
    prepare_oasst1,
    prepare_oasst1_evaluation,
    write_jsonl_atomic,
)


def _row(
    message_id,
    parent_id,
    role,
    text,
    *,
    tree_id="tree-1",
    rank=None,
    language="en",
    review_result=True,
    deleted=False,
    labels=None,
    synthetic=False,
):
    return {
        "message_id": message_id,
        "parent_id": parent_id,
        "message_tree_id": tree_id,
        "role": role,
        "text": text,
        "lang": language,
        "tree_state": "ready_for_export",
        "review_result": review_result,
        "deleted": deleted,
        "synthetic": synthetic,
        "rank": rank,
        "labels": labels or {"name": ["spam", "pii"], "value": [0, 0]},
        "created_date": f"2023-01-01T00:00:0{len(message_id) % 10}+00:00",
    }



def test_build_sft_examples_preserves_ranked_turns_without_crossing_sibling_branches():
    rows = [
        _row("root-1", None, "prompter", "Explain lists."),
        _row("answer-worse", "root-1", "assistant", "Unranked answer.", rank=1),
        _row("answer-best", "root-1", "assistant", "A list is ordered.", rank=0),
        _row("followup-best", "answer-best", "prompter", "And tuples?"),
        _row("final-best", "followup-best", "assistant", "Tuples are immutable."),
        _row("orphan-root", None, "prompter", "Explain dictionaries.", tree_id="tree-2"),
        _row("orphan-answer", "orphan-root", "assistant", "A dictionary maps keys.", tree_id="tree-2", rank=0),
        _row("flagged-root", None, "prompter", "Unsafe branch.", tree_id="tree-3"),
        _row(
            "flagged-answer", "flagged-root", "assistant", "Contains personal data.",
            tree_id="tree-3", rank=0,
            labels={"name": ["pii"], "value": [1]},
        ),
        _row("deleted-root", None, "prompter", "Deleted branch.", tree_id="tree-4", deleted=True),
        _row(
            "deleted-answer", "deleted-root", "assistant", "Should not be included.",
            tree_id="tree-4", rank=0,
        ),
        _row(
            "unreviewed-root", None, "prompter", "Unreviewed branch.",
            tree_id="tree-5", review_result=False,
        ),
        _row(
            "unreviewed-answer", "unreviewed-root", "assistant", "Should not be included.",
            tree_id="tree-5", rank=0,
        ),
        _row("foreign-root", None, "prompter", "Pregunta.", tree_id="tree-6", language="es"),
        _row(
            "foreign-answer", "foreign-root", "assistant", "Respuesta.",
            tree_id="tree-6", language="es", rank=0,
        ),
        _row("synthetic-root", None, "prompter", "Synthetic branch.", tree_id="tree-7"),
        _row(
            "synthetic-answer", "synthetic-root", "assistant",
            "A generated response.", tree_id="tree-7", rank=0, synthetic=True,
        ),
        _row("raw-label-root", None, "prompter", "Raw labels branch.", tree_id="tree-8"),
        _row(
            "raw-label-answer", "raw-label-root", "assistant",
            "Has a PII label.", tree_id="tree-8", rank=0,
            labels={"pii": {"value": 1.0, "count": 3}},
        ),
    ]

    examples = build_sft_examples(rows, max_conversations=10, seed=3)

    assert len(examples) == 3
    assert {item["source"]["message_tree_id"] for item in examples} == {
        "tree-1", "tree-2"
    }
    by_target = {item["source"]["assistant_message_id"]: item for item in examples}
    assert set(by_target) == {"answer-best", "final-best", "orphan-answer"}
    assert "answer-worse" not in by_target

    first = by_target["answer-best"]
    assert first["messages"][0] == {
        "role": "system",
        "content": DEFAULT_SYSTEM_PROMPT,
    }
    assert [message["role"] for message in first["messages"][1:]] == [
        "user", "assistant"
    ]
    assert [message["content"] for message in first["messages"][1:]] == [
        "Explain lists.", "A list is ordered."
    ]
    assert first["source"]["message_ids"] == ["root-1", "answer-best"]

    followup = by_target["final-best"]
    assert [message["role"] for message in followup["messages"][1:]] == [
        "user", "assistant", "user", "assistant"
    ]
    assert [message["content"] for message in followup["messages"][1:]] == [
        "Explain lists.", "A list is ordered.", "And tuples?", "Tuples are immutable."
    ]
    assert followup["source"]["message_ids"] == [
        "root-1", "answer-best", "followup-best", "final-best"
    ]


def test_prepare_oasst1_uses_pinned_revision_and_returns_file_digest(
    tmp_path, monkeypatch
):
    calls = []
    rows = [
        _row("root-1", None, "prompter", "Question one?"),
        _row("answer-1", "root-1", "assistant", "Answer one.", rank=0),
        _row("root-2", None, "prompter", "Question two?", tree_id="tree-2"),
        _row(
            "answer-2", "root-2", "assistant", "Answer two.",
            tree_id="tree-2", rank=0,
        ),
    ]

    fake_datasets = ModuleType("datasets")

    def fake_load_dataset(dataset_id, *, split, revision):
        calls.append({
            "dataset_id": dataset_id,
            "split": split,
            "revision": revision,
        })
        return rows

    fake_datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    output = tmp_path / "train.jsonl"
    report = prepare_oasst1(
        output,
        max_conversations=10,
        seed=11,
        language="en",
        split="train",
    )

    assert calls == [{
        "dataset_id": DATASET_ID,
        "split": "train",
        "revision": DATASET_REVISION,
    }]
    assert report["dataset"] == DATASET_ID
    assert report["revision"] == DATASET_REVISION
    assert report["license"] == DATASET_LICENSE
    assert report["conversations"] == 2
    assert report["assistant_turn_examples"] == 2
    assert report["example_unit"] == "rank_preferred_assistant_turn"
    assert report["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    assert len([
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]) == 2


def test_build_oasst1_evaluation_examples_uses_final_assistant_as_reference():
    rows = [
        _row("root-1", None, "prompter", "Question one?"),
        _row("answer-1", "root-1", "assistant", "First answer.", rank=0),
        _row("followup-1", "answer-1", "prompter", "Follow-up?"),
        _row("answer-2", "followup-1", "assistant", "Second answer."),
        _row("root-2", None, "prompter", "Question two?", tree_id="tree-2"),
        _row(
            "answer-3", "root-2", "assistant", "Another reference.",
            tree_id="tree-2", rank=0,
        ),
    ]

    examples = build_oasst1_evaluation_examples(rows, max_examples=10, seed=3)

    assert len(examples) == 3
    by_reference = {example["reference"]: example for example in examples}
    assert set(by_reference) == {
        "First answer.", "Second answer.", "Another reference."
    }
    second = by_reference["Second answer."]
    assert [message["role"] for message in second["messages"]] == [
        "system", "user", "assistant", "user"
    ]
    assert second["messages"][0] == {
        "role": "system",
        "content": DEFAULT_SYSTEM_PROMPT,
    }
    assert second["category"] == "oasst1_validation"
    assert second["source"]["split"] == "validation"
    assert second["source"]["assistant_message_id"] == "answer-2"


def test_prepare_oasst1_evaluation_loads_validation_split_and_writes_refs(
    tmp_path, monkeypatch
):
    calls = []
    rows = [
        _row("root-1", None, "prompter", "Question one?"),
        _row("answer-1", "root-1", "assistant", "Answer one.", rank=0),
        _row("root-2", None, "prompter", "Question two?", tree_id="tree-2"),
        _row(
            "answer-2", "root-2", "assistant", "Answer two.",
            tree_id="tree-2", rank=0,
        ),
    ]
    fake_datasets = ModuleType("datasets")

    def fake_load_dataset(dataset_id, *, split, revision):
        calls.append((dataset_id, split, revision))
        return rows

    fake_datasets.load_dataset = fake_load_dataset
    monkeypatch.setitem(sys.modules, "datasets", fake_datasets)

    output = tmp_path / "validation.jsonl"
    report = prepare_oasst1_evaluation(output, max_examples=10, seed=5)

    assert calls == [(DATASET_ID, "validation", DATASET_REVISION)]
    assert report["split"] == "validation"
    assert report["examples"] == 2
    assert report["sha256"] == hashlib.sha256(output.read_bytes()).hexdigest()
    records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert all(record["messages"][-1]["role"] == "user" for record in records)
    assert all(record["reference"] for record in records)
    assert all(record["source"]["split"] == "validation" for record in records)


def test_build_sft_examples_is_deterministic_and_respects_limit():
    rows = []
    for index in range(6):
        tree = f"tree-{index}"
        rows.extend([
            _row(f"root-{index}", None, "prompter", f"Question {index}", tree_id=tree),
            _row(
                f"answer-{index}", f"root-{index}", "assistant",
                f"Answer {index}", tree_id=tree, rank=0,
            ),
        ])

    first = build_sft_examples(rows, max_conversations=3, seed=42)
    second = build_sft_examples(rows, max_conversations=3, seed=42)

    assert first == second
    assert len(first) == 3


@pytest.mark.parametrize(
    ("max_conversations", "seed", "message"),
    [
        (0, 1, "max_conversations"),
        (1, -1, "seed"),
        (True, 1, "max_conversations"),
    ],
)
def test_build_sft_examples_rejects_invalid_limits(max_conversations, seed, message):
    with pytest.raises(ValueError, match=message):
        build_sft_examples([], max_conversations=max_conversations, seed=seed)


def test_write_jsonl_atomic_writes_provenance_and_removes_temporary_file(tmp_path):
    output = tmp_path / "train.jsonl"
    examples = [
        {
            "messages": [
                {"role": "user", "content": "Question?"},
                {"role": "assistant", "content": "Answer."},
            ],
            "source": {"dataset": DATASET_ID, "license": DATASET_LICENSE},
        },
        {
            "messages": [
                {"role": "user", "content": "Another question?"},
                {"role": "assistant", "content": "Another answer."},
            ],
            "source": {"dataset": DATASET_ID, "license": DATASET_LICENSE},
        },
    ]

    path, count = write_jsonl_atomic(examples, output)

    assert path == output.resolve()
    assert count == 2
    parsed = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(parsed) == 2
    assert all(item["source"]["license"] == "Apache-2.0" for item in parsed)
    assert list(tmp_path.glob(".train.jsonl.*.tmp")) == []


def test_write_jsonl_atomic_preserves_previous_file_when_stream_fails(tmp_path):
    output = tmp_path / "train.jsonl"
    output.write_text("known good data\n", encoding="utf-8")

    def broken_examples():
        yield {
            "messages": [
                {"role": "user", "content": "Question?"},
                {"role": "assistant", "content": "Answer."},
            ]
        }
        raise RuntimeError("simulated source failure")

    with pytest.raises(RuntimeError, match="simulated source failure"):
        write_jsonl_atomic(broken_examples(), output)

    assert output.read_text(encoding="utf-8") == "known good data\n"
    assert list(tmp_path.glob(".train.jsonl.*.tmp")) == []


def test_write_jsonl_atomic_requires_at_least_two_conversations(tmp_path):
    output = tmp_path / "train.jsonl"
    output.write_text("previous\n", encoding="utf-8")

    with pytest.raises(ValueError, match="At least two prepared conversations"):
        write_jsonl_atomic([
            {
                "messages": [
                    {"role": "user", "content": "Only one?"},
                    {"role": "assistant", "content": "Yes."},
                ]
            }
        ], output)

    assert output.read_text(encoding="utf-8") == "previous\n"
