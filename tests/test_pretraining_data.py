import json

import numpy as np
import pytest
import torch

import train


def configure_paths(monkeypatch, tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    source = data_dir / "input.jsonl"
    records = []
    base_text = "the quick brown fox jumps over the lazy dog. café naïve 東京 🙂 "
    for index in range(400):
        records.append({
            "id": f"document-{index:04d}",
            "text": (base_text * 4) + f" record number {index}.",
        })
    source.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    tokenizer = tmp_path / "tokenizer.json"
    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"
    test_bin = data_dir / "test.bin"
    manifest = data_dir / "pretraining_manifest.json"

    monkeypatch.setattr(train, "DATA_FILE", str(source))
    monkeypatch.setattr(train, "TOKENIZER_FILE", str(tokenizer))
    monkeypatch.setattr(train, "TRAIN_BIN", str(train_bin))
    monkeypatch.setattr(train, "VAL_BIN", str(val_bin))
    monkeypatch.setattr(train, "TEST_BIN", str(test_bin))
    monkeypatch.setattr(train, "MANIFEST_FILE", str(manifest))
    monkeypatch.setattr(train, "TOKENIZER_SAMPLE_SIZE", 500)
    monkeypatch.setattr(train, "TOKENIZER_VOCAB_SIZE", 280)
    monkeypatch.setattr(train, "MAX_DATA_CHARS", 200_000)
    monkeypatch.setattr(train, "BLOCK_SIZE", 16)
    monkeypatch.setattr(train, "TRAIN_SPLIT", 0.8)
    monkeypatch.setattr(train, "VAL_SPLIT", 0.1)
    monkeypatch.setattr(train, "TEST_SPLIT", 0.1)
    monkeypatch.setattr(train, "BATCH_SIZE", 2)
    train.clear_batch_cache()
    return source, tokenizer, train_bin, val_bin, manifest


def test_pretraining_rejects_byte_bpe_vocab_that_leaves_no_uint16_eos_id(
    monkeypatch, tmp_path
):
    configure_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(train, "TOKENIZER_VOCAB_SIZE", 65_536)
    with pytest.raises(ValueError, match="reserved EOS token"):
        train.prepare_data()


def test_perplexity_is_exponential_of_cross_entropy_and_validates_input():
    assert train.perplexity_from_loss(0.0) == pytest.approx(1.0)
    assert train.perplexity_from_loss(1.0) == pytest.approx(np.e)
    assert train.perplexity_from_loss(2.0) == pytest.approx(np.e ** 2)
    for invalid in (-1.0, float("nan"), float("inf"), True, "2.0"):
        with pytest.raises(ValueError, match="finite non-negative"):
            train.perplexity_from_loss(invalid)


def test_prepare_data_streams_documents_and_writes_three_eos_terminated_splits(
    monkeypatch, tmp_path
):
    from pretraining_data import document_split, iter_documents
    from tokenizer import BPETokenizer

    source, tokenizer_path, train_bin, val_bin, manifest = configure_paths(
        monkeypatch, tmp_path
    )
    vocab_size = train.prepare_data()

    assert vocab_size == 281  # 280 byte-BPE IDs plus one reserved EOS ID.
    test_bin = source.parent / "test.bin"
    assert train_bin.exists() and val_bin.exists() and test_bin.exists()
    report = json.loads(manifest.read_text(encoding="utf-8"))
    assert report["signature"]["source_size_bytes"] == source.stat().st_size
    assert report["signature"]["source_sha256"] == train._sha256_file(str(source))
    assert report["signature"]["split_algorithm"] == "sha256-split-group-id-mod-100-v2"
    assert report["signature"]["eos_token_id"] == 280

    tokenizer = BPETokenizer.load(str(tokenizer_path))
    assert tokenizer.eos_token_id == 280
    expected = {"train": [], "val": [], "test": []}
    documents_by_split = {"train": 0, "val": 0, "test": 0}
    for document in iter_documents(source):
        split = document_split(document["id"])
        expected[split].extend(tokenizer.encode(document["text"]) + [tokenizer.eos_token_id])
        documents_by_split[split] += 1

    paths = {"train": train_bin, "val": val_bin, "test": test_bin}
    for split, path in paths.items():
        actual = np.fromfile(path, dtype=np.uint16).astype(int).tolist()
        assert actual == expected[split]
        metadata = report["splits"][split]
        assert metadata["documents"] == documents_by_split[split]
        assert metadata["tokens"] == len(expected[split])
        assert len(metadata["ranges"]) == documents_by_split[split]
        assert sum(item["length"] for item in metadata["ranges"]) == len(expected[split])
        assert report[f"{split}_sha256"] == train._sha256_file(str(path))
        assert path.stat().st_size == len(expected[split]) * 2


def test_document_split_is_stable_and_never_assigns_one_id_twice():
    from pretraining_data import document_split

    assignments = {
        document_id: document_split(document_id)
        for document_id in (
            f"oasst1:conversation-{index}"
            for index in range(10_000)
        )
    }
    assert set(assignments.values()) == {"train", "val", "test"}
    assert all(
        document_split(document_id) == split
        for document_id, split in assignments.items()
    )


def test_prepare_data_rebuilds_cache_when_source_changes(monkeypatch, tmp_path):
    source, tokenizer, train_bin, val_bin, manifest = configure_paths(monkeypatch, tmp_path)
    train.prepare_data()
    train.get_batch("train", "cpu")  # hold an open memmap before regenerating
    before = json.loads(manifest.read_text(encoding="utf-8"))["signature"]["source_size_bytes"]

    with source.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "id": "new-document-unique",
            "text": "additional training document " * 30,
        }) + "\n")
    train.prepare_data()
    after = json.loads(manifest.read_text(encoding="utf-8"))["signature"]["source_size_bytes"]

    assert after > before
    assert train_bin.exists() and val_bin.exists()
    assert (source.parent / "test.bin").exists()
    assert not train._DATA_CACHE


def test_get_batch_returns_shifted_integer_tensors_with_masked_padding(
    monkeypatch, tmp_path
):
    source, tokenizer, train_bin, val_bin, manifest = configure_paths(
        monkeypatch, tmp_path
    )
    train.prepare_data()
    monkeypatch.setattr(train, "BLOCK_SIZE", 512)
    train.clear_batch_cache()

    for split in ("train", "val", "test"):
        x, y = train.get_batch(split, "cpu")
        assert x.shape == (2, 512)
        assert y.shape == (2, 512)
        assert x.dtype == torch.long
        assert y.dtype == torch.long
        for row in range(2):
            valid_targets = int((y[row] != -100).sum().item())
            assert 1 <= valid_targets <= 512
            assert torch.equal(x[row, 1:valid_targets], y[row, :valid_targets - 1])
            assert torch.all(y[row, valid_targets:] == -100)


def test_get_batch_never_crosses_document_boundaries(monkeypatch, tmp_path):
    source, tokenizer_path, train_bin, val_bin, manifest = configure_paths(
        monkeypatch, tmp_path
    )
    train.prepare_data()
    monkeypatch.setattr(train, "BLOCK_SIZE", 512)
    train.clear_batch_cache()

    metadata = json.loads(manifest.read_text(encoding="utf-8"))["splits"]["train"]
    tokens = np.fromfile(train_bin, dtype=np.uint16)
    for _ in range(4):
        x, y = train.get_batch("train", "cpu")
        for row in range(x.shape[0]):
            valid_count = int((y[row] != -100).sum().item())
            input_row = x[row, :valid_count].numpy()
            target_row = y[row, :valid_count].numpy()
            matched_one_document = False
            for item in metadata["ranges"]:
                offset = item["offset"]
                length = item["length"]
                if length - 1 < valid_count:
                    continue
                for start in range(length - valid_count):
                    expected_input = tokens[offset + start:offset + start + valid_count]
                    expected_target = tokens[
                        offset + start + 1:offset + start + valid_count + 1
                    ]
                    if (
                        np.array_equal(input_row, expected_input)
                        and np.array_equal(target_row, expected_target)
                    ):
                        matched_one_document = True
                        break
                if matched_one_document:
                    break
            assert matched_one_document, "sample contained tokens from more than one document"


def test_get_batch_rejects_unknown_split():
    with pytest.raises(ValueError, match="split must be"):
        train.get_batch("other", "cpu")

def test_cache_signature_detects_tokenizer_content_change_with_same_metadata(
    monkeypatch, tmp_path
):
    import os

    _source, tokenizer, *_rest = configure_paths(monkeypatch, tmp_path)
    tokenizer.write_bytes(b"tokenizer-a")
    original = tokenizer.stat()
    first = train._cache_signature(str(tokenizer), vocab_size=256)

    tokenizer.write_bytes(b"tokenizer-b")
    os.utime(
        tokenizer,
        ns=(original.st_atime_ns, original.st_mtime_ns),
    )
    second = train._cache_signature(str(tokenizer), vocab_size=256)

    assert first["tokenizer_size_bytes"] == second["tokenizer_size_bytes"]
    assert first["tokenizer_mtime_ns"] == second["tokenizer_mtime_ns"]
    assert first["tokenizer_sha256"] != second["tokenizer_sha256"]



def test_cache_signature_detects_source_content_change_with_same_metadata(
    monkeypatch, tmp_path
):
    import os

    source, tokenizer, *_rest = configure_paths(monkeypatch, tmp_path)
    tokenizer.write_text("same tokenizer", encoding="utf-8")
    original = source.stat()
    source.write_bytes(b"x" * original.st_size)
    os.utime(
        source,
        ns=(original.st_atime_ns, original.st_mtime_ns),
    )
    first = train._cache_signature(str(tokenizer), vocab_size=256)

    source.write_bytes(b"y" * original.st_size)
    os.utime(
        source,
        ns=(original.st_atime_ns, original.st_mtime_ns),
    )
    second = train._cache_signature(str(tokenizer), vocab_size=256)

    assert first["source_size_bytes"] == second["source_size_bytes"]
    assert first["source_mtime_ns"] == second["source_mtime_ns"]
    assert first["source_sha256"] != second["source_sha256"]


def test_prepare_data_rejects_existing_tokenizer_with_wrong_requested_vocab(
    monkeypatch, tmp_path
):
    _source, tokenizer_path, *_rest = configure_paths(monkeypatch, tmp_path)
    monkeypatch.setattr(train, "TOKENIZER_VOCAB_SIZE", 280)
    train.prepare_data()
    assert tokenizer_path.is_file()

    monkeypatch.setattr(train, "TOKENIZER_VOCAB_SIZE", 281)
    with pytest.raises(ValueError, match="Existing tokenizer has"):
        train.prepare_data()


def test_interrupted_token_pair_replacement_removes_old_manifest(
    monkeypatch, tmp_path
):
    import os

    _source, _tokenizer, train_bin, val_bin, manifest = configure_paths(
        monkeypatch, tmp_path
    )
    train.prepare_data()
    assert manifest.is_file()

    train_bin.unlink()
    real_replace = os.replace

    def fail_validation_replace(source_path, destination_path):
        if os.path.abspath(destination_path) == os.path.abspath(val_bin):
            raise OSError("simulated interrupted validation-token replacement")
        return real_replace(source_path, destination_path)

    monkeypatch.setattr(train.os, "replace", fail_validation_replace)
    with pytest.raises(OSError, match="simulated interrupted"):
        train.prepare_data()

    assert not manifest.exists()



def test_one_step_pretraining_creates_a_loadable_checkpoint(monkeypatch, tmp_path, preserve_global_rng_state):
    from checkpoint_utils import load_model_checkpoint, validate_tokenizer_checkpoint
    from tokenizer import BPETokenizer

    evaluation_rng_states = []
    original_estimate_loss = train.estimate_loss

    def capture_evaluation_boundary(model, device):
        evaluation_rng_states.append(train.capture_rng_state())
        return original_estimate_loss(model, device)

    monkeypatch.setattr(train, "estimate_loss", capture_evaluation_boundary)

    original_clip_grad_norm = torch.nn.utils.clip_grad_norm_
    strict_gradient_checks = []

    def capture_strict_gradient_check(parameters, max_norm, **kwargs):
        strict_gradient_checks.append(kwargs.get("error_if_nonfinite"))
        return original_clip_grad_norm(parameters, max_norm, **kwargs)

    monkeypatch.setattr(
        torch.nn.utils, "clip_grad_norm_", capture_strict_gradient_check
    )

    _source, tokenizer_path, train_bin, val_bin, _manifest = configure_paths(
        monkeypatch, tmp_path
    )
    checkpoint_path = tmp_path / "pretrained.pt"

    overrides = {
        "CHECKPOINT_PATH": str(checkpoint_path),
        "BLOCK_SIZE": 16,
        "N_LAYER": 1,
        "N_HEAD": 2,
        "N_EMBD": 8,
        "DROPOUT": 0.0,
        "BIAS": True,
        "BATCH_SIZE": 2,
        "MAX_ITERS": 2,
        "LEARNING_RATE": 1e-3,
        "WEIGHT_DECAY": 0.01,
        "BETA1": 0.9,
        "BETA2": 0.95,
        "GRAD_CLIP": 1.0,
        "WARMUP_ITERS": 0,
        "LR_DECAY_ITERS": 2,
        "MIN_LR": 1e-5,
        "EVAL_INTERVAL": 3,
        "SAVE_INTERVAL": 2,
        "EVAL_ITERS": 1,
        "LOG_INTERVAL": 1,
        "SEED": 123,
        "DEVICE": "cpu",
        "ACTIVE_CONFIG": None,
    }
    for name, value in overrides.items():
        monkeypatch.setattr(train, name, value)

    numpy_rng_state = np.random.get_state()
    torch_rng_state = torch.get_rng_state()
    cuda_rng_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    try:
        train.train(resume=False)

        assert checkpoint_path.is_file()
        assert strict_gradient_checks and all(strict_gradient_checks)
        model, metadata = load_model_checkpoint(
            checkpoint_path, "cpu", include_training_state=True
        )
        tokenizer = BPETokenizer.load(str(tokenizer_path))
        assert model.config.block_size == 16
        assert model.config.n_layer == 1
        assert model.config.vocab_size == len(tokenizer)
        assert metadata["step"] == 2
        assert metadata["rng_state"]["numpy"]["bit_generator"] == "MT19937"
        # Step 0 is evaluated in the loop. Step 2 is only a periodic-save
        # boundary, so final validation must be replayed when resuming at step 2.
        assert len(evaluation_rng_states) == 2
        assert metadata["rng_state"]["numpy"] == evaluation_rng_states[-1]["numpy"]
        assert torch.equal(
            metadata["rng_state"]["torch_cpu"],
            evaluation_rng_states[-1]["torch_cpu"],
        )
        assert validate_tokenizer_checkpoint(tokenizer_path, metadata) is True
        assert train_bin.is_file() and val_bin.is_file()
    finally:
        train.clear_batch_cache()
        np.random.set_state(numpy_rng_state)
        torch.set_rng_state(torch_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)



def test_capture_and_restore_mps_rng_state(monkeypatch):
    from types import SimpleNamespace

    original_state = torch.tensor([11, 12, 13, 14], dtype=torch.uint8)
    checkpoint_state = torch.tensor([1, 3, 5, 7], dtype=torch.uint8)
    backend_state = {"value": original_state.clone()}
    restored_states = []

    def get_rng_state():
        return backend_state["value"].clone()

    def set_rng_state(state):
        backend_state["value"] = state.clone()
        restored_states.append(state.clone())

    fake_mps = SimpleNamespace(
        get_rng_state=get_rng_state,
        set_rng_state=set_rng_state,
    )
    monkeypatch.setattr(torch, "mps", fake_mps, raising=False)

    backend_settings = getattr(torch.backends, "mps", None)
    if backend_settings is None:
        monkeypatch.setattr(
            torch.backends,
            "mps",
            SimpleNamespace(is_available=lambda: True),
            raising=False,
        )
    else:
        monkeypatch.setattr(backend_settings, "is_available", lambda: True)

    captured = train.capture_rng_state()
    assert torch.equal(captured["torch_mps"], original_state)
    captured["torch_mps"] = checkpoint_state.clone()

    assert train.restore_rng_state(captured) is True
    assert len(restored_states) == 3
    assert torch.equal(restored_states[0], checkpoint_state)
    assert torch.equal(restored_states[1], original_state)
    assert torch.equal(restored_states[2], checkpoint_state)
    assert torch.equal(backend_state["value"], checkpoint_state)


def test_mps_rng_state_is_portable_to_cpu_only_runtime(monkeypatch):
    from types import SimpleNamespace

    expected_state = torch.tensor([2, 4, 6, 8], dtype=torch.uint8)
    monkeypatch.setattr(
        torch,
        "mps",
        SimpleNamespace(
            get_rng_state=lambda: expected_state,
            set_rng_state=lambda _state: pytest.fail(
                "MPS RNG must not be restored when MPS is unavailable"
            ),
        ),
        raising=False,
    )

    backend_settings = getattr(torch.backends, "mps", None)
    if backend_settings is None:
        monkeypatch.setattr(
            torch.backends,
            "mps",
            SimpleNamespace(is_available=lambda: False),
            raising=False,
        )
    else:
        monkeypatch.setattr(backend_settings, "is_available", lambda: False)

    state = {
        "numpy": {
            "bit_generator": "MT19937",
            "keys": np.random.get_state()[1].astype(np.uint32).tolist(),
            "position": int(np.random.get_state()[2]),
            "has_gauss": int(np.random.get_state()[3]),
            "cached_gaussian": float(np.random.get_state()[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": [],
        "torch_mps": expected_state,
    }
    with pytest.warns(
        RuntimeWarning,
        match="Saved MPS RNG state could not be restored",
    ):
        assert train.restore_rng_state(state) is True


def test_periodic_non_boundary_checkpoint_saves_pre_validation_rng(
    monkeypatch, tmp_path
):
    _source, _tokenizer, _train_bin, _val_bin, _manifest = configure_paths(
        monkeypatch, tmp_path
    )
    checkpoint_path = tmp_path / "periodic-checkpoint.pt"

    evaluation_rng_states = []
    evaluation_losses = []
    checkpoint_rng_states = {}
    original_estimate_loss = train.estimate_loss

    def capture_evaluation_state(model, device):
        evaluation_rng_states.append(train.capture_rng_state())
        losses = original_estimate_loss(model, device)
        evaluation_losses.append(losses["val"])
        return losses

    def capture_saved_checkpoint(
        model, optimizer, step, val_loss, rng_state=None, best_val_loss=None
    ):
        checkpoint_rng_states[step] = {
            "rng_state": rng_state,
            "best_val_loss": best_val_loss,
        }

    monkeypatch.setattr(train, "estimate_loss", capture_evaluation_state)
    monkeypatch.setattr(train, "save_checkpoint", capture_saved_checkpoint)

    overrides = {
        "CHECKPOINT_PATH": str(checkpoint_path),
        "BLOCK_SIZE": 16,
        "N_LAYER": 1,
        "N_HEAD": 2,
        "N_EMBD": 8,
        "DROPOUT": 0.0,
        "BIAS": True,
        "BATCH_SIZE": 2,
        "MAX_ITERS": 3,
        "LEARNING_RATE": 1e-3,
        "WEIGHT_DECAY": 0.01,
        "BETA1": 0.9,
        "BETA2": 0.95,
        "GRAD_CLIP": 1.0,
        "WARMUP_ITERS": 0,
        "LR_DECAY_ITERS": 3,
        "MIN_LR": 1e-5,
        "EVAL_INTERVAL": 2,
        "SAVE_INTERVAL": 1,
        "EVAL_ITERS": 1,
        "LOG_INTERVAL": 1,
        "SEED": 123,
        "DEVICE": "cpu",
        "ACTIVE_CONFIG": None,
    }
    for name, value in overrides.items():
        monkeypatch.setattr(train, name, value)

    numpy_rng_state = np.random.get_state()
    torch_rng_state = torch.get_rng_state()
    cuda_rng_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    mps_backend = train._available_mps_rng_backend()
    mps_rng_state = (
        mps_backend.get_rng_state() if mps_backend is not None else None
    )
    try:
        train.train(resume=False)

        # Evaluations occur at steps 0, 1 (periodic save), 2, then final.
        assert len(evaluation_rng_states) == 4
        assert 1 in checkpoint_rng_states
        saved_checkpoint = checkpoint_rng_states[1]
        saved_state = saved_checkpoint["rng_state"]
        pre_validation_state = evaluation_rng_states[1]

        assert saved_checkpoint["best_val_loss"] == min(evaluation_losses[:2])
        assert checkpoint_rng_states[3]["best_val_loss"] == min(evaluation_losses)
        assert saved_state["numpy"] == pre_validation_state["numpy"]
        assert torch.equal(
            saved_state["torch_cpu"],
            pre_validation_state["torch_cpu"],
        )
        assert len(saved_state["torch_cuda"]) == len(pre_validation_state["torch_cuda"])
        assert all(
            torch.equal(actual, expected)
            for actual, expected in zip(
                saved_state["torch_cuda"],
                pre_validation_state["torch_cuda"],
            )
        )
        if saved_state.get("torch_mps") is not None:
            assert torch.equal(
                saved_state["torch_mps"],
                pre_validation_state["torch_mps"],
            )
    finally:
        train.clear_batch_cache()
        np.random.set_state(numpy_rng_state)
        torch.set_rng_state(torch_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)
        if mps_backend is not None and mps_rng_state is not None:
            mps_backend.set_rng_state(mps_rng_state)


def test_overlapping_eval_and_save_intervals_still_save_worse_checkpoint(
    monkeypatch, tmp_path
):
    _source, _tokenizer, _train_bin, _val_bin, _manifest = configure_paths(
        monkeypatch, tmp_path
    )
    checkpoint_path = tmp_path / "overlapping-interval-checkpoint.pt"

    validation_losses = iter([0.5, 0.8, 0.7, 0.9])
    saved_checkpoints = []


    def fake_estimate_loss(model, device):
        # Consume random values to model the batch draws performed by validation.
        np.random.randint(0, 10_000)
        torch.randint(0, 10_000, (1,))
        value = next(validation_losses)
        return {"train": value + 0.1, "val": value}

    def capture_saved_checkpoint(
        model, optimizer, step, val_loss, rng_state=None, best_val_loss=None
    ):
        saved_checkpoints.append({
            "step": step,
            "val_loss": val_loss,
            "best_val_loss": best_val_loss,
            "rng_state": rng_state,
        })

    monkeypatch.setattr(train, "estimate_loss", fake_estimate_loss)
    monkeypatch.setattr(train, "save_checkpoint", capture_saved_checkpoint)

    overrides = {
        "CHECKPOINT_PATH": str(checkpoint_path),
        "BLOCK_SIZE": 16,
        "N_LAYER": 1,
        "N_HEAD": 2,
        "N_EMBD": 8,
        "DROPOUT": 0.0,
        "BIAS": True,
        "BATCH_SIZE": 2,
        "MAX_ITERS": 3,
        "LEARNING_RATE": 1e-3,
        "WEIGHT_DECAY": 0.01,
        "BETA1": 0.9,
        "BETA2": 0.95,
        "GRAD_CLIP": 1.0,
        "WARMUP_ITERS": 0,
        "LR_DECAY_ITERS": 3,
        "MIN_LR": 1e-5,
        "EVAL_INTERVAL": 1,
        "SAVE_INTERVAL": 2,
        "EVAL_ITERS": 1,
        "LOG_INTERVAL": 1,
        "SEED": 123,
        "DEVICE": "cpu",
        "ACTIVE_CONFIG": None,
    }
    for name, value in overrides.items():
        monkeypatch.setattr(train, name, value)

    numpy_rng_state = np.random.get_state()
    torch_rng_state = torch.get_rng_state()
    cuda_rng_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    mps_backend = train._available_mps_rng_backend()
    mps_rng_state = (
        mps_backend.get_rng_state() if mps_backend is not None else None
    )
    try:
        train.train(resume=False)

        # Step 0 saves the first best checkpoint. Step 2 is both an evaluation
        # and periodic-save boundary; it must save even though loss worsened.
        step_two = [item for item in saved_checkpoints if item["step"] == 2]
        assert len(step_two) == 1
        assert step_two[0]["val_loss"] == 0.7
        assert step_two[0]["best_val_loss"] == 0.5
        assert step_two[0]["rng_state"] is not None
    finally:
        train.clear_batch_cache()
        np.random.set_state(numpy_rng_state)
        torch.set_rng_state(torch_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)
        if mps_backend is not None and mps_rng_state is not None:
            mps_backend.set_rng_state(mps_rng_state)


def test_pretraining_gradient_clipping_rejects_non_finite_gradients():
    model = torch.nn.Linear(2, 2)
    model.weight.grad = torch.full_like(model.weight, float("nan"))
    model.bias.grad = torch.zeros_like(model.bias)

    with pytest.raises(RuntimeError, match="non-finite"):
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            float("inf"),
            error_if_nonfinite=True,
        )


@pytest.mark.parametrize("initial_training_mode", [True, False])
def test_estimate_loss_rejects_non_finite_loss_and_restores_model_mode(
    monkeypatch, initial_training_mode
):
    class NonFiniteLossModel:
        def __init__(self):
            self.training = initial_training_mode

        def eval(self):
            self.training = False

        def train(self, mode=True):
            self.training = mode

        def __call__(self, inputs, targets=None):
            return torch.zeros((1, 1, 2)), torch.tensor(float("nan"))

    monkeypatch.setattr(train, "EVAL_ITERS", 1)
    monkeypatch.setattr(
        train,
        "get_batch",
        lambda split, device: (
            torch.zeros((1, 1), dtype=torch.long),
            torch.zeros((1, 1), dtype=torch.long),
        ),
    )
    model = NonFiniteLossModel()

    with pytest.raises(RuntimeError, match="train loss became non-finite"):
        train.estimate_loss(model, "cpu")

    assert model.training is initial_training_mode


def test_estimate_test_loss_uses_only_held_out_documents_and_restores_mode(monkeypatch):
    class FiniteLossModel:
        def __init__(self):
            self.training = True

        def eval(self):
            self.training = False

        def train(self, mode=True):
            self.training = mode

        def __call__(self, inputs, targets=None):
            return torch.zeros((1, 1, 2)), torch.tensor(0.75)

    seen_splits = []
    monkeypatch.setattr(train, "EVAL_ITERS", 2)

    def test_batch(split, device):
        seen_splits.append(split)
        return (
            torch.zeros((1, 1), dtype=torch.long),
            torch.zeros((1, 1), dtype=torch.long),
        )

    monkeypatch.setattr(train, "get_batch", test_batch)
    model = FiniteLossModel()
    assert train.estimate_test_loss(model, "cpu") == pytest.approx(0.75)
    assert seen_splits == ["test", "test"]
    assert model.training is True


def test_prepare_data_rebuilds_same_size_corrupted_token_cache(monkeypatch, tmp_path):
    _source, _tokenizer, train_bin, val_bin, manifest = configure_paths(
        monkeypatch, tmp_path
    )
    train.prepare_data()
    before = json.loads(manifest.read_text(encoding="utf-8"))
    original_train_bytes = train_bin.read_bytes()

    corrupted = bytearray(original_train_bytes)
    corrupted[len(corrupted) // 2] ^= 0x01
    train_bin.write_bytes(corrupted)
    assert train_bin.stat().st_size == len(original_train_bytes)
    assert train._sha256_file(str(train_bin)) != before["train_sha256"]

    train.prepare_data()

    after = json.loads(manifest.read_text(encoding="utf-8"))
    assert train_bin.read_bytes() == original_train_bytes
    assert after["train_sha256"] == train._sha256_file(str(train_bin))
    assert after["val_sha256"] == train._sha256_file(str(val_bin))

@pytest.mark.parametrize(
    ("max_iters", "save_interval", "expected_phase"),
    [
        (4, 3, "before"),
        (3, 1, "before"),
        (3, 2, "after"),
    ],
)
def test_final_checkpoint_preserves_rng_for_the_next_resume_boundary(
    monkeypatch,
    tmp_path,
    preserve_global_rng_state,
    max_iters,
    save_interval,
    expected_phase,
):
    _source, _tokenizer, _train_bin, _val_bin, _manifest = configure_paths(
        monkeypatch, tmp_path
    )
    checkpoint_path = tmp_path / "final-resume-boundary-checkpoint.pt"
    validation_rng_states = []
    saved_checkpoints = []
    original_estimate_loss = train.estimate_loss

    def capture_evaluation_states(model, device):
        before = train.capture_rng_state()
        losses = original_estimate_loss(model, device)
        after = train.capture_rng_state()
        validation_rng_states.append({"before": before, "after": after})
        return losses

    def capture_saved_checkpoint(
        model, optimizer, step, val_loss, rng_state=None, best_val_loss=None
    ):
        saved_checkpoints.append({
            "step": step,
            "rng_state": rng_state,
            "best_val_loss": best_val_loss,
        })

    monkeypatch.setattr(train, "estimate_loss", capture_evaluation_states)
    monkeypatch.setattr(train, "save_checkpoint", capture_saved_checkpoint)

    overrides = {
        "CHECKPOINT_PATH": str(checkpoint_path),
        "BLOCK_SIZE": 16,
        "N_LAYER": 1,
        "N_HEAD": 2,
        "N_EMBD": 8,
        "DROPOUT": 0.0,
        "BIAS": True,
        "BATCH_SIZE": 2,
        "MAX_ITERS": max_iters,
        "LEARNING_RATE": 1e-3,
        "WEIGHT_DECAY": 0.01,
        "BETA1": 0.9,
        "BETA2": 0.95,
        "GRAD_CLIP": 1.0,
        "WARMUP_ITERS": 0,
        "LR_DECAY_ITERS": max_iters,
        "MIN_LR": 1e-5,
        "EVAL_INTERVAL": 2,
        "SAVE_INTERVAL": save_interval,
        "EVAL_ITERS": 1,
        "LOG_INTERVAL": 1,
        "SEED": 123,
        "DEVICE": "cpu",
        "ACTIVE_CONFIG": None,
    }
    for name, value in overrides.items():
        monkeypatch.setattr(train, name, value)

    try:
        train.train(resume=False)

        final_checkpoints = [
            checkpoint for checkpoint in saved_checkpoints
            if checkpoint["step"] == max_iters
        ]
        assert len(final_checkpoints) == 1
        assert validation_rng_states
        saved_state = final_checkpoints[0]["rng_state"]
        expected_state = validation_rng_states[-1][expected_phase]

        assert saved_state["numpy"] == expected_state["numpy"]
        assert torch.equal(saved_state["torch_cpu"], expected_state["torch_cpu"])
        assert len(saved_state["torch_cuda"]) == len(expected_state["torch_cuda"])
        assert all(
            torch.equal(actual, expected)
            for actual, expected in zip(
                saved_state["torch_cuda"], expected_state["torch_cuda"]
            )
        )
        if expected_state.get("torch_mps") is None:
            assert saved_state.get("torch_mps") is None
        else:
            assert torch.equal(
                saved_state["torch_mps"], expected_state["torch_mps"]
            )
    finally:
        train.clear_batch_cache()

def test_pretraining_best_checkpoint_is_not_overwritten_by_worse_resume_state(
    monkeypatch, tmp_path
):
    from checkpoint_utils import load_model_checkpoint
    from model import GPT, GPTConfig

    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text('{"test": "tokenizer"}', encoding="utf-8")
    resume_path = tmp_path / "pretrained.pt"
    monkeypatch.setattr(train, "TOKENIZER_FILE", str(tokenizer_path))
    monkeypatch.setattr(train, "CHECKPOINT_PATH", str(resume_path))
    monkeypatch.setattr(train, "ACTIVE_CONFIG", {"preset": "test"})

    config = GPTConfig(
        vocab_size=280,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config)
    optimizer = model.configure_optimizer(learning_rate=1e-3)
    best_path = train._best_checkpoint_path()

    train.save_checkpoint(
        model, optimizer, step=1, val_loss=0.5, best_val_loss=0.5
    )
    first_best = torch.load(best_path, map_location="cpu", weights_only=True)
    first_best_state = {
        name: tensor.clone()
        for name, tensor in first_best["model"].items()
    }

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)

    train.save_checkpoint(
        model, optimizer, step=2, val_loss=0.8, best_val_loss=0.5
    )
    latest = torch.load(resume_path, map_location="cpu", weights_only=True)
    retained_best = torch.load(best_path, map_location="cpu", weights_only=True)

    assert latest["step"] == 2
    assert latest["val_loss"] == 0.8
    assert latest["best_val_loss"] == 0.5
    assert retained_best["step"] == 1
    assert retained_best["val_loss"] == 0.5
    assert retained_best["checkpoint_kind"] == "best_validation"
    for name, tensor in first_best_state.items():
        assert torch.equal(retained_best["model"][name], tensor)

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)
    train.save_checkpoint(
        model, optimizer, step=3, val_loss=0.4, best_val_loss=0.4
    )
    improved_best = torch.load(best_path, map_location="cpu", weights_only=True)
    assert improved_best["step"] == 3
    assert improved_best["val_loss"] == 0.4

    loaded, metadata = load_model_checkpoint(best_path, "cpu")
    assert metadata["step"] == 3
    assert metadata["training"]["method"] == "causal_lm_pretraining"
    assert loaded.config == config

def test_document_split_keeps_distinct_prefix_documents_from_one_tree_together():
    from pretraining_data import document_split

    first = document_split("oasst1:tree-a:answer-1", split_group_id="tree-a")
    second = document_split("oasst1:tree-a:answer-2", split_group_id="tree-a")
    assert first == second


def test_iter_documents_preserves_optional_split_group_id(tmp_path):
    from pretraining_data import iter_documents

    source = tmp_path / "grouped.jsonl"
    source.write_text(
        json.dumps({
            "id": "oasst1:tree-a:answer-1",
            "split_group_id": "tree-a",
            "text": "question answer",
        }) + "\n",
        encoding="utf-8",
    )
    assert list(iter_documents(source)) == [{
        "id": "oasst1:tree-a:answer-1",
        "split_group_id": "tree-a",
        "text": "question answer",
    }]

