import json

import pytest

from download_data import save_articles


def test_save_articles_atomically_replaces_existing_corpus(tmp_path):
    output = tmp_path / "input.jsonl"
    output.write_text("previous corpus", encoding="utf-8")

    written = save_articles(
        [
            {"id": "article-1", "title": "First", "text": "first article"},
            {"id": "article-2", "title": "Second", "text": "second article"},
        ],
        output,
        target_bytes=1,
    )

    records = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]
    assert records == [
        {"id": "article-1", "text": "First\n\nfirst article"}
    ]
    expected_line = json.dumps(
        records[0], ensure_ascii=False, separators=(",", ":")
    ) + "\n"
    assert written == len(expected_line.encode("utf-8"))
    assert list(tmp_path.glob(".input.jsonl.*.tmp")) == []


def test_save_articles_preserves_existing_corpus_when_stream_fails(tmp_path):
    output = tmp_path / "input.jsonl"
    output.write_text("known good corpus", encoding="utf-8")

    def interrupted_stream():
        yield {"id": "article-1", "text": "partial downloaded article"}
        raise RuntimeError("simulated network interruption")

    with pytest.raises(RuntimeError, match="simulated network interruption"):
        save_articles(interrupted_stream(), output, target_bytes=10_000)

    assert output.read_text(encoding="utf-8") == "known good corpus"
    assert list(tmp_path.glob(".input.jsonl.*.tmp")) == []


def test_save_articles_rejects_empty_stream_without_replacing_existing_file(
    tmp_path,
):
    output = tmp_path / "input.jsonl"
    output.write_text("known good corpus", encoding="utf-8")

    with pytest.raises(RuntimeError, match="no non-empty article text"):
        save_articles([{"text": "  "}, {"text": ""}], output)

    assert output.read_text(encoding="utf-8") == "known good corpus"
    assert list(tmp_path.glob(".input.jsonl.*.tmp")) == []


def test_save_articles_requires_a_stable_document_id(tmp_path):
    output = tmp_path / "input.jsonl"
    output.write_text("known good corpus", encoding="utf-8")

    with pytest.raises(ValueError, match="stable id"):
        save_articles([{"text": "article without identity"}], output)

    assert output.read_text(encoding="utf-8") == "known good corpus"
