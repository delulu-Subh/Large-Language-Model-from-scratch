import pytest

from download_data import save_articles


def test_save_articles_atomically_replaces_existing_corpus(tmp_path):
    output = tmp_path / "input.txt"
    output.write_text("previous corpus", encoding="utf-8")

    written = save_articles(
        [
            {"text": "first article"},
            {"text": "second article"},
        ],
        output,
        target_bytes=1,
    )

    assert output.read_text(encoding="utf-8") == "first article\n\n"
    assert written == len("first article\n\n".encode("utf-8"))
    assert list(tmp_path.glob(".input.txt.*.tmp")) == []


def test_save_articles_preserves_existing_corpus_when_stream_fails(tmp_path):
    output = tmp_path / "input.txt"
    output.write_text("known good corpus", encoding="utf-8")

    def interrupted_stream():
        yield {"text": "partial downloaded article"}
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

    with pytest.raises(RuntimeError, match="no non-empty article text"):
        save_articles([{"text": "  "}, {"text": ""}], output)

    assert output.read_text(encoding="utf-8") == "known good corpus"
    assert list(tmp_path.glob(".input.txt.*.tmp")) == []
