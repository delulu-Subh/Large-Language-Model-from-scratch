import json

import pytest

from download_data import save_articles


def test_save_articles_atomically_replaces_existing_corpus(tmp_path):
    output = tmp_path / "input.txt"
    output.write_text("previous corpus", encoding="utf-8")

    written = save_articles(
        [
            {"id": 101, "title": "First", "text": "first article"},
            {"id": 102, "title": "Second", "text": "second article"},
        ],
        output,
        target_bytes=1,
    )

    record = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert record == {
        "id": "wikipedia:101",
        "title": "First",
        "text": "first article",
    }
    assert written == output.stat().st_size
    assert list(tmp_path.glob(".input.txt.*.tmp")) == []


def test_save_articles_preserves_existing_corpus_when_stream_fails(tmp_path):
    output = tmp_path / "input.txt"
    output.write_text("known good corpus", encoding="utf-8")

    def interrupted_stream():
        yield {"id": 11, "title": "Partial", "text": "partial downloaded article"}
        raise RuntimeError("simulated network interruption")

    with pytest.raises(RuntimeError, match="simulated network interruption"):
        save_articles(interrupted_stream(), output, target_bytes=10_000)

    assert output.read_text(encoding="utf-8") == "known good corpus"
    assert list(tmp_path.glob(".input.txt.*.tmp")) == []


def test_save_articles_rejects_empty_stream_without_replacing_existing_file(
    tmp_path,
):
    output = tmp_path / "input.txt"
    output.write_text("known good corpus", encoding="utf-8")

    with pytest.raises(RuntimeError, match="no non-empty article documents"):
        save_articles([{"id": 1, "text": "  "}, {"id": 2, "text": ""}], output)

    assert output.read_text(encoding="utf-8") == "known good corpus"
    assert list(tmp_path.glob(".input.txt.*.tmp")) == []


def test_save_articles_rejects_duplicate_or_missing_stable_ids(tmp_path):
    output = tmp_path / "input.jsonl"
    with pytest.raises(ValueError, match="Duplicate Wikipedia article id"):
        save_articles(
            [
                {"id": 7, "title": "A", "text": "first"},
                {"id": 7, "title": "B", "text": "second"},
            ],
            output,
            target_bytes=10_000,
        )
    assert not output.exists()

    with pytest.raises(ValueError, match="stable id"):
        save_articles([{"text": "no stable ID"}], output, target_bytes=10_000)
    assert not output.exists()
