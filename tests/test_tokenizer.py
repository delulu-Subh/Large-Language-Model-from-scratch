import random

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
        assert tokenizer.encode(sample) == naive_encode(tokenizer, sample)


def test_tokenizer_save_load_round_trip(tmp_path):
    text = "Hello, MiniGPT! café 🙂\n" * 10
    tokenizer = BPETokenizer()
    tokenizer.train(text, vocab_size=360)
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))

    loaded = BPETokenizer.load(str(path))
    assert loaded.decode(loaded.encode(text)) == text


def test_unknown_unicode_bytes_round_trip():
    text = "नमस्ते, مرحبا, こんにちは, 🙂"
    tokenizer = BPETokenizer()
    tokenizer.train(("English training text " * 20), vocab_size=280)
    assert tokenizer.decode(tokenizer.encode(text)) == text
