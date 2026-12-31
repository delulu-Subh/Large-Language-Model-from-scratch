import json
import random

import pytest

from tokenizer import BPETokenizer


def naive_encode(tokenizer, text):
    ids = list(text.encode("utf-8"))
    while len(ids) >= 2:
        pairs = set(zip(ids, ids[1:]))
        pair = min(
            (pair for pair in pairs if pair in tokenizer.merges),
            key=lambda pair: tokenizer.merges[pair],
            default=None,
        )
        if pair is None:
            break
        merged = []
        index = 0
        while index < len(ids):
            if index < len(ids) - 1 and (ids[index], ids[index + 1]) == pair:
                merged.append(tokenizer.merges[pair])
                index += 2
            else:
                merged.append(ids[index])
                index += 1
        ids = merged
    return ids


def test_heap_encoder_matches_original_merge_order():
    training_text = (
        "the quick brown fox jumps over the lazy dog. "
        "MiniGPT learns language from bytes and merges. "
        "café naïve 東京 🙂\n"
    ) * 30
    tokenizer = BPETokenizer()
    tokenizer.train(training_text, vocab_size=420)

    samples = [
        "",
        "the the the",
        "abababababab",
        "café naïve 東京 🙂",
        "line one\nline two\n",
        training_text[:1000],
    ]
    rng = random.Random(42)
    alphabet = "abcde 123!?\n"
    samples.extend(
        "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 200)))
        for _ in range(100)
    )

    for sample in samples:
        expected = naive_encode(tokenizer, sample)
        assert tokenizer.encode(sample) == expected
        assert tokenizer.encode_bytes(sample.encode("utf-8")) == expected


def test_tokenizer_save_load_round_trip(tmp_path):
    text = "Hello, MiniGPT! café 🙂\n" * 10
    tokenizer = BPETokenizer()
    tokenizer.train(text, vocab_size=360)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))

    loaded = BPETokenizer.load(str(path))
    assert loaded.decode(loaded.encode(text)) == text


def test_reserved_eos_token_is_saved_loaded_and_hidden_from_decoded_text(tmp_path):
    text = "EOS round-trip café 東京 🙂 " * 20
    tokenizer = BPETokenizer()
    tokenizer.train(text, vocab_size=320)
    base_vocab_size = len(tokenizer.vocab)

    eos_id = tokenizer.add_special_token("<|endoftext|>")
    assert eos_id == base_vocab_size
    assert tokenizer.eos_token_id == eos_id
    assert len(tokenizer) == base_vocab_size + 1
    encoded = tokenizer.encode(text) + [eos_id]
    assert tokenizer.decode(encoded) == text

    path = tmp_path / "tokenizer-with-eos.json"
    tokenizer.save(str(path))
    loaded = BPETokenizer.load(str(path))
    assert loaded.eos_token_id == eos_id
    assert len(loaded) == base_vocab_size + 1
    assert loaded.decode(loaded.encode(text) + [loaded.eos_token_id]) == text


def test_legacy_tokenizer_without_special_token_metadata_still_loads(tmp_path):
    text = "legacy tokenizer remains compatible " * 20
    tokenizer = BPETokenizer()
    tokenizer.train(text, vocab_size=300)
    path = tmp_path / "legacy-tokenizer.json"
    tokenizer.save(str(path))

    import json
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload.pop("special_tokens", None)
    payload.pop("total_vocab_size", None)
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = BPETokenizer.load(str(path))
    assert loaded.eos_token_id is None
    assert len(loaded) == len(tokenizer.vocab)
    assert loaded.decode(loaded.encode(text)) == text


def test_unknown_unicode_bytes_round_trip():
    text = "नमस्ते, مرحبا, こんにちは, 🙂"
    tokenizer = BPETokenizer()
    tokenizer.train(("English training text " * 20), vocab_size=280)
    assert tokenizer.decode(tokenizer.encode(text)) == text


def naive_train(text, vocab_size):
    ids = list(text.encode("utf-8"))
    merges = {}
    vocab = {index: bytes([index]) for index in range(256)}

    for merge_index in range(vocab_size - 256):
        counts = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        if not counts:
            break
        best_pair = max(counts, key=lambda pair: (counts[pair], pair))
        new_id = 256 + merge_index
        merges[best_pair] = new_id
        vocab[new_id] = vocab[best_pair[0]] + vocab[best_pair[1]]

        merged = []
        index = 0
        while index < len(ids):
            if index < len(ids) - 1 and (ids[index], ids[index + 1]) == best_pair:
                merged.append(new_id)
                index += 2
            else:
                merged.append(ids[index])
                index += 1
        ids = merged
    return merges, vocab


def test_incremental_training_matches_original_bpe_merge_decisions():
    rng = random.Random(91)
    samples = [
        "aaaaabbbbccccc" * 5,
        "abababababababab",
        "the quick brown fox jumps over the lazy dog " * 5,
        "café 東京 🙂\n" * 5,
    ]
    alphabet = "abcde 123!?\n"
    samples.extend(
        "".join(rng.choice(alphabet) for _ in range(rng.randint(5, 250)))
        for _ in range(120)
    )

    for sample in samples:
        expected_merges, expected_vocab = naive_train(sample, vocab_size=330)
        tokenizer = BPETokenizer()
        tokenizer.train(sample, vocab_size=330)
        assert tokenizer.merges == expected_merges
        assert tokenizer.vocab == expected_vocab


def test_saved_vocab_size_is_actual_size_when_corpus_runs_out_of_pairs(tmp_path):
    tokenizer = BPETokenizer()
    tokenizer.train("aaaa", vocab_size=300)

    assert len(tokenizer) < 300
    assert tokenizer.vocab_size == len(tokenizer)

    path = tmp_path / "small-tokenizer.json"
    tokenizer.save(str(path))
    loaded = BPETokenizer.load(str(path))
    assert loaded.vocab_size == len(loaded)



def test_atomic_tokenizer_save_failure_preserves_previous_file(tmp_path, monkeypatch):
    import os
    import pytest
    import tokenizer as tokenizer_module

    path = tmp_path / "tokenizer.json"
    path.write_text('{"known_good": true}', encoding="utf-8")
    bpe = BPETokenizer()
    bpe.train("simple tokenizer data " * 20, vocab_size=280)

    def fail_replace(source, destination):
        raise OSError("simulated tokenizer replace failure")

    monkeypatch.setattr(tokenizer_module.os, "replace", fail_replace)
    with pytest.raises(OSError, match="simulated tokenizer replace failure"):
        bpe.save(str(path))

    assert path.read_text(encoding="utf-8") == '{"known_good": true}'
    assert list(tmp_path.glob("tokenizer.json.*.tmp")) == []



def test_tokenizer_load_rejects_non_contiguous_vocabulary_ids(tmp_path):
    tokenizer = BPETokenizer()
    tokenizer.train("A compact tokenizer validation sample. " * 20, vocab_size=300)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))

    data = json.loads(path.read_text(encoding="utf-8"))
    data["vocab"] = [entry for entry in data["vocab"] if entry[0] != 17]
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="contiguous"):
        BPETokenizer.load(str(path))


def test_tokenizer_load_rejects_non_sequential_merge_ids(tmp_path):
    tokenizer = BPETokenizer()
    tokenizer.train("A compact tokenizer validation sample. " * 20, vocab_size=300)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))

    data = json.loads(path.read_text(encoding="utf-8"))
    data["merges"][0][2] += 1
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="sequential"):
        BPETokenizer.load(str(path))


def test_tokenizer_load_rejects_merge_vocab_byte_mismatch(tmp_path):
    tokenizer = BPETokenizer()
    tokenizer.train("A compact tokenizer validation sample. " * 20, vocab_size=300)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))

    data = json.loads(path.read_text(encoding="utf-8"))
    data["vocab"][256][1] = "00"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match merge"):
        BPETokenizer.load(str(path))



@pytest.mark.parametrize("vocab_size", [True, 0, 256, -1, 300.5, 65_537])
def test_tokenizer_train_rejects_invalid_vocabulary_sizes(vocab_size):
    tokenizer = BPETokenizer()
    with pytest.raises(ValueError, match="between 257 and 65,536"):
        tokenizer.train("sample text", vocab_size=vocab_size)


def test_tokenizer_load_rejects_merge_references_to_unknown_ids(tmp_path):
    tokenizer = BPETokenizer()
    tokenizer.train("A compact tokenizer validation sample. " * 20, vocab_size=300)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))

    data = json.loads(path.read_text(encoding="utf-8"))
    data["merges"][0][0] = -1
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="references a token"):
        BPETokenizer.load(str(path))



def test_tokenizer_load_rejects_vocabularies_that_exceed_uint16_capacity(tmp_path):
    tokenizer = BPETokenizer()
    tokenizer.train("A compact tokenizer validation sample. " * 20, vocab_size=300)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))

    data = json.loads(path.read_text(encoding="utf-8"))
    data["vocab_size"] = 65_537
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="between 256 and 65,536"):
        BPETokenizer.load(str(path))
