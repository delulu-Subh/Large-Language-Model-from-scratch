from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from config import build_arg_parser, get_config
from model import GPT, GPTConfig

import train


def test_nano_preset_and_cli_overrides_are_applied_to_training():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--preset", "nano",
        "--n_layer", "3",
        "--batch_size", "4",
        "--max_iters", "7",
        "--warmup_iters", "1",
        "--lr_decay_iters", "7",
        "--eval_interval", "2",
        "--save_interval", "3",
        "--eval_iters", "1",
        "--device", "cpu",
        "--data_dir", "test-data",
        "--checkpoint", "test-output/checkpoint.pt",
        "--tokenizer", "test-output/tokenizer.json",
    ])
    config = get_config(args)

    assert config.model.n_layer == 3
    assert config.model.n_embd == 64
    assert config.train.batch_size == 4
    assert config.train.max_iters == 7
    assert config.train.warmup_iters == 1
    assert config.train.lr_decay_iters == 7
    assert Path(config.paths.raw_text) == Path("test-data/input.jsonl")
    assert Path(config.paths.train_bin) == Path("test-data/train.bin")
    assert config.paths.checkpoint == "test-output/checkpoint.pt"
    assert config.paths.tokenizer == "test-output/tokenizer.json"


def test_apply_config_updates_all_training_controls(monkeypatch):
    parser = build_arg_parser()
    args = parser.parse_args([
        "--preset", "nano",
        "--batch_size", "3",
        "--max_iters", "9",
        "--warmup_iters", "0",
        "--lr_decay_iters", "9",
        "--eval_interval", "2",
        "--save_interval", "4",
        "--eval_iters", "1",
        "--log_interval", "1",
        "--val_split", "0.2",
        "--device", "cpu",
        "--data_dir", "custom-data",
        "--checkpoint", "custom-output/model.pt",
        "--tokenizer", "custom-output/tokenizer.json",
    ])
    config = get_config(args)

    globals_to_restore = [
        "DATA_FILE", "TOKENIZER_FILE", "TRAIN_BIN", "VAL_BIN", "TEST_BIN",
        "CHECKPOINT_PATH", "MANIFEST_FILE", "TOKENIZER_VOCAB_SIZE",
        "TRAIN_SPLIT", "VAL_SPLIT", "BLOCK_SIZE", "N_LAYER", "N_HEAD", "N_EMBD",
        "DROPOUT", "BIAS", "BATCH_SIZE", "MAX_ITERS",
        "LEARNING_RATE", "WEIGHT_DECAY", "BETA1", "BETA2",
        "GRAD_CLIP", "WARMUP_ITERS", "LR_DECAY_ITERS", "MIN_LR",
        "EVAL_INTERVAL", "SAVE_INTERVAL", "EVAL_ITERS", "LOG_INTERVAL",
        "SEED", "DEVICE", "ACTIVE_CONFIG",
    ]
    for name in globals_to_restore:
        monkeypatch.setattr(train, name, getattr(train, name))

    train.apply_config(config, device=args.device)

    assert Path(train.DATA_FILE) == Path("custom-data/input.jsonl")
    assert Path(train.TEST_BIN) == Path("custom-data/test.bin")
    assert Path(train.TRAIN_BIN) == Path("custom-data/train.bin")
    assert train.CHECKPOINT_PATH == "custom-output/model.pt"
    assert train.TOKENIZER_FILE == "custom-output/tokenizer.json"
    assert train.VAL_SPLIT == pytest.approx(0.2)
    assert train.TRAIN_SPLIT == pytest.approx(0.7)
    assert train.BATCH_SIZE == 3
    assert train.MAX_ITERS == 9
    assert train.BLOCK_SIZE == 128
    assert train.N_LAYER == 2
    assert train.N_HEAD == 2
    assert train.N_EMBD == 64
    assert train.DEVICE == "cpu"
    assert train.ACTIVE_CONFIG["preset"] == "nano"


def test_config_rejects_invalid_architecture_and_dropout():
    parser = build_arg_parser()
    args = parser.parse_args(["--n_head", "0"])
    try:
        get_config(args)
    except ValueError as exc:
        assert "must be positive" in str(exc)
    else:
        raise AssertionError("Expected invalid architecture to be rejected")

    args = parser.parse_args(["--dropout", "1.0"])
    try:
        get_config(args)
    except ValueError as exc:
        assert "dropout" in str(exc)
    else:
        raise AssertionError("Expected invalid dropout to be rejected")



def test_resume_rejects_architecture_mismatch(tmp_path, monkeypatch):
    current_config = GPTConfig(
        vocab_size=300,
        block_size=32,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(current_config)
    optimizer = model.configure_optimizer(learning_rate=1e-3)
    checkpoint_config = GPTConfig(
        vocab_size=300,
        block_size=64,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    checkpoint_path = tmp_path / "resume.pt"
    torch.save({
        "step": 4,
        "val_loss": 1.5,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "config": asdict(checkpoint_config),
    }, checkpoint_path)
    monkeypatch.setattr(train, "CHECKPOINT_PATH", str(checkpoint_path))

    with pytest.raises(ValueError, match="architecture differs"):
        train.load_checkpoint(model, optimizer, "cpu")



def test_max_iters_override_updates_decay_horizon_unless_explicit():
    parser = build_arg_parser()
    automatic = get_config(parser.parse_args([
        "--max_iters", "900",
        "--warmup_iters", "20",
    ]))
    explicit = get_config(parser.parse_args([
        "--max_iters", "900",
        "--warmup_iters", "20",
        "--lr_decay_iters", "700",
    ]))

    assert automatic.train.lr_decay_iters == 900
    assert explicit.train.lr_decay_iters == 700


def test_config_rejects_invalid_cosine_decay_interval():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--max_iters", "100",
        "--warmup_iters", "20",
        "--lr_decay_iters", "20",
    ])
    with pytest.raises(ValueError, match="lr_decay_iters"):
        get_config(args)


def test_config_rejects_invalid_optimizer_and_generation_settings():
    parser = build_arg_parser()
    invalid_cases = [
        (["--weight_decay", "-0.1"], "weight_decay"),
        (["--seed", "-1"], "seed must be non-negative"),
        (["--beta1", "1.0"], "beta1 and beta2"),
        (["--beta2", "-0.01"], "beta1 and beta2"),
        (["--top_k", "-1"], "top_k"),
        (["--max_new_tokens", "0"], "max_new_tokens"),
    ]
    for arguments, expected_error in invalid_cases:
        with pytest.raises(ValueError, match=expected_error):
            get_config(parser.parse_args(arguments))


def test_config_rejects_non_finite_optimizer_values():
    parser = build_arg_parser()
    for arguments, expected in [
        (["--lr", "nan"], "learning rate must be finite"),
        (["--weight_decay", "inf"], "weight decay must be finite"),
        (["--beta1", "nan"], "AdamW beta1 must be finite"),
        (["--min_lr", "nan"], "minimum learning rate must be finite"),
    ]:
        with pytest.raises(ValueError, match=expected):
            get_config(parser.parse_args(arguments))


@pytest.mark.parametrize(
    ("first", "second", "path"),
    [
        ("raw_text", "tokenizer", "data/input.txt"),
        ("raw_text", "train_bin", "data/input.txt"),
        ("train_bin", "val_bin", "data/shared.bin"),
        ("checkpoint", "tokenizer", "artifacts/shared.pt"),
        ("checkpoint", "raw_text", "data/input.txt"),
    ],
)
def test_config_rejects_colliding_pretraining_paths(first, second, path):
    from config import Config

    config = Config()
    setattr(config.paths, first, path)
    setattr(config.paths, second, path)

    with pytest.raises(
        ValueError,
        match="paths must not refer to the same file",
    ):
        config.validate()


@pytest.mark.parametrize(
    ("data_dir", "file_path"),
    [
        ("data/input.txt", "data/input.txt"),
        ("data/input.txt/cache", "data/input.txt"),
        ("data/tokenizer.json/cache", "data/tokenizer.json"),
    ],
)
def test_config_rejects_data_directory_overlapping_file_paths(data_dir, file_path):
    from config import Config

    config = Config()
    config.paths.data_dir = data_dir
    if file_path == "data/tokenizer.json":
        config.paths.tokenizer = file_path
    else:
        config.paths.raw_text = file_path

    with pytest.raises(
        ValueError,
        match="data_dir path must not equal or be nested beneath",
    ):
        config.validate()


def test_config_rejects_collision_with_pretraining_staging_path():
    from config import Config

    config = Config()
    config.paths.raw_text = f"{config.paths.train_bin}.tmp"

    with pytest.raises(
        ValueError,
        match="raw_text and train_cache_staging paths must not refer to the same file",
    ):
        config.validate()


def test_config_rejects_data_dir_that_is_an_existing_file(tmp_path):
    from config import Config

    data_file = tmp_path / "not-a-directory"
    data_file.write_text("not a directory", encoding="utf-8")
    config = Config()
    config.paths.data_dir = str(data_file)

    with pytest.raises(ValueError, match="data_dir path must not be an existing file"):
        config.validate()


def test_config_rejects_data_dir_nested_beneath_an_existing_file(tmp_path):
    from config import Config

    data_file = tmp_path / "not-a-directory"
    data_file.write_text("not a directory", encoding="utf-8")
    config = Config()
    config.paths.data_dir = str(data_file / "nested")

    with pytest.raises(ValueError, match="data_dir path must not be an existing file"):
        config.validate()


def test_config_rejects_data_dir_colliding_with_cache_staging_file():
    from config import Config

    config = Config()
    config.paths.data_dir = f"{config.paths.train_bin}.tmp"

    with pytest.raises(
        ValueError,
        match="data_dir path must not equal or be nested beneath the train_cache_staging path",
    ):
        config.validate()


def test_config_rejects_pretraining_manifest_path_collision():
    from config import Config

    config = Config()
    config.paths.raw_text = "data/pretraining_manifest.json"

    with pytest.raises(
        ValueError,
        match="raw_text path must not overwrite the pretraining manifest",
    ):
        config.validate()


def test_config_rejects_vocab_size_that_overflows_uint16_cache():
    parser = build_arg_parser()
    with pytest.raises(ValueError, match="unsigned 16-bit IDs"):
        get_config(parser.parse_args(["--vocab_size", "65537"]))

    maximum = get_config(parser.parse_args(["--vocab_size", "65535"]))
    assert maximum.model.vocab_size == 65535
    with pytest.raises(ValueError, match="reserved EOS token"):
        get_config(parser.parse_args(["--vocab_size", "65536"]))


def test_pretraining_rng_state_round_trips_numpy_and_torch_sequences(preserve_global_rng_state):
    import numpy as np
    import torch

    original_numpy_seed = 1937
    original_torch_seed = 9271
    np.random.seed(original_numpy_seed)
    torch.manual_seed(original_torch_seed)

    saved = train.capture_rng_state()
    expected_numpy = np.random.randint(0, 2**31, size=12).tolist()
    expected_torch = torch.randint(0, 2**31, (12,)).tolist()

    np.random.seed(4)
    torch.manual_seed(8)
    assert train.restore_rng_state(saved) is True

    actual_numpy = np.random.randint(0, 2**31, size=12).tolist()
    actual_torch = torch.randint(0, 2**31, (12,)).tolist()
    assert actual_numpy == expected_numpy
    assert actual_torch == expected_torch


def test_restore_rng_state_warns_when_saved_mps_state_cannot_be_restored(
    monkeypatch,
):
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch,
        "mps",
        SimpleNamespace(
            get_rng_state=lambda: torch.tensor([1], dtype=torch.uint8),
            set_rng_state=lambda _state: pytest.fail(
                "MPS state must not be restored when MPS is unavailable"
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

    state = train.capture_rng_state()
    state["torch_mps"] = torch.tensor([1, 2, 3], dtype=torch.uint8)
    with pytest.warns(RuntimeWarning, match="Saved MPS RNG state could not be restored"):
        assert train.restore_rng_state(state) is True


def test_validate_rng_state_rejects_malformed_mps_state_without_changing_rng(
    monkeypatch,
):
    class FakeMPSBackend:
        def __init__(self):
            self.original = torch.tensor([7, 8], dtype=torch.uint8)
            self.state = self.original.clone()

        def get_rng_state(self):
            return self.state.clone()

        def set_rng_state(self, value):
            if torch.equal(value, torch.tensor([9, 9], dtype=torch.uint8)):
                raise RuntimeError("invalid MPS generator state")
            self.state = value.clone()

    backend = FakeMPSBackend()
    monkeypatch.setattr(train, "_available_mps_rng_backend", lambda: backend)
    malformed = {
        "torch_mps": torch.tensor([9, 9], dtype=torch.uint8),
    }

    with pytest.raises(ValueError, match="Checkpoint MPS RNG state is invalid"):
        train.validate_rng_state(malformed)

    assert torch.equal(backend.state, backend.original)


def test_restore_rng_state_warns_when_checkpoint_has_no_cuda_state(
    monkeypatch,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        lambda _states: pytest.fail("No CUDA state should be restored"),
    )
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
        "torch_mps": None,
    }
    with pytest.warns(RuntimeWarning, match="Checkpoint has no CUDA RNG state"):
        assert train.restore_rng_state(state) is True


def test_restore_rng_state_warns_when_checkpoint_has_no_mps_state(
    monkeypatch,
):
    from types import SimpleNamespace

    monkeypatch.setattr(
        torch,
        "mps",
        SimpleNamespace(
            get_rng_state=lambda: torch.tensor([1], dtype=torch.uint8),
            set_rng_state=lambda _state: pytest.fail(
                "No MPS state should be restored"
            ),
        ),
        raising=False,
    )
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
        "torch_mps": None,
    }
    # Keep the test independent of whether the host also has CUDA.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.warns(RuntimeWarning, match="Checkpoint has no MPS RNG state"):
        assert train.restore_rng_state(state) is True


def test_restore_rng_state_warns_when_cuda_device_count_differs(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "set_rng_state_all",
        lambda _states: pytest.fail("Mismatched CUDA states must not be restored"),
    )

    state = {
        "numpy": {
            "bit_generator": "MT19937",
            "keys": np.random.get_state()[1].astype(np.uint32).tolist(),
            "position": int(np.random.get_state()[2]),
            "has_gauss": int(np.random.get_state()[3]),
            "cached_gaussian": float(np.random.get_state()[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": [
            torch.tensor([1], dtype=torch.uint8),
            torch.tensor([2], dtype=torch.uint8),
        ],
        "torch_mps": None,
    }
    with pytest.warns(RuntimeWarning, match="Saved CUDA RNG state could not be restored"):
        assert train.restore_rng_state(state) is True


def test_load_legacy_checkpoint_without_best_loss_uses_checkpoint_val_loss(
    tmp_path, monkeypatch
):
    config = GPTConfig(
        vocab_size=300,
        block_size=32,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config)
    optimizer = model.configure_optimizer(learning_rate=1e-3)
    checkpoint_path = tmp_path / "legacy-best-loss.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text('{"paired": true}', encoding="utf-8")
    monkeypatch.setattr(train, "CHECKPOINT_PATH", str(checkpoint_path))
    monkeypatch.setattr(train, "TOKENIZER_FILE", str(tokenizer_path))

    train.save_checkpoint(model, optimizer, step=4, val_loss=1.25)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint.pop("best_val_loss")
    torch.save(checkpoint, checkpoint_path)

    _, best_val_loss = train.load_checkpoint(model, optimizer, "cpu")
    assert best_val_loss == 1.25


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("step", -1, "step must be a non-negative integer"),
        ("step", True, "step must be a non-negative integer"),
        ("val_loss", float("nan"), "val_loss must be a finite number"),
        ("val_loss", float("inf"), "val_loss must be a finite number"),
        ("best_val_loss", float("nan"), "best_val_loss must be a finite number"),
        ("best_val_loss", 2.0, "best_val_loss cannot exceed val_loss"),
    ],
)
def test_load_checkpoint_rejects_invalid_metadata_before_state_mutation(
    tmp_path, monkeypatch, field, value, message
):
    import numpy as np

    config = GPTConfig(
        vocab_size=300,
        block_size=32,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config)
    optimizer = model.configure_optimizer(learning_rate=1e-3)
    checkpoint_path = tmp_path / "invalid-metadata.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text('{"paired": true}', encoding="utf-8")
    monkeypatch.setattr(train, "CHECKPOINT_PATH", str(checkpoint_path))
    monkeypatch.setattr(train, "TOKENIZER_FILE", str(tokenizer_path))

    train.save_checkpoint(
        model, optimizer, step=4, val_loss=1.25, best_val_loss=0.75
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint[field] = value
    # Ensure load would mutate these objects if scalar metadata checks ran late.
    checkpoint["model"]["transformer.wpe.weight"] = (
        checkpoint["model"]["transformer.wpe.weight"] + 1.0
    )
    checkpoint["rng_state"]["torch_cpu"] = torch.zeros_like(
        checkpoint["rng_state"]["torch_cpu"]
    )
    torch.save(checkpoint, checkpoint_path)

    original_weight = model.transformer["wpe"].weight.detach().clone()
    original_rng = torch.get_rng_state().clone()
    original_numpy = np.random.get_state()
    with pytest.raises(ValueError, match=message):
        train.load_checkpoint(model, optimizer, "cpu")

    assert torch.equal(model.transformer["wpe"].weight, original_weight)
    assert torch.equal(torch.get_rng_state(), original_rng)
    current_numpy = np.random.get_state()
    assert current_numpy[0] == original_numpy[0]
    assert np.array_equal(current_numpy[1], original_numpy[1])
    assert current_numpy[2:] == original_numpy[2:]


def test_load_checkpoint_rejects_non_finite_optimizer_state_before_mutating_training_state(
    tmp_path, monkeypatch, preserve_global_rng_state
):
    config = GPTConfig(
        vocab_size=300,
        block_size=32,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config)
    optimizer = model.configure_optimizer(learning_rate=1e-3)
    checkpoint_path = tmp_path / "malformed-optimizer.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text('{"paired": true}', encoding="utf-8")
    monkeypatch.setattr(train, "CHECKPOINT_PATH", str(checkpoint_path))
    monkeypatch.setattr(train, "TOKENIZER_FILE", str(tokenizer_path))

    train.save_checkpoint(model, optimizer, step=4, val_loss=1.25)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint["model"]["transformer.wpe.weight"] = (
        checkpoint["model"]["transformer.wpe.weight"] + 1.0
    )
    checkpoint["optimizer"]["param_groups"][0]["lr"] = 0.5
    parameter_id = checkpoint["optimizer"]["param_groups"][0]["params"][0]
    parameter = optimizer.param_groups[0]["params"][0]
    checkpoint["optimizer"]["state"][parameter_id] = {
        "step": torch.tensor(1.0),
        "exp_avg": torch.full_like(parameter, float("nan")),
        "exp_avg_sq": torch.zeros_like(parameter),
    }
    torch.save(checkpoint, checkpoint_path)

    original_weight = model.transformer["wpe"].weight.detach().clone()
    optimizer.param_groups[0]["lr"] = 0.01234
    original_cpu_rng = torch.get_rng_state().clone()
    original_numpy_rng = np.random.get_state()

    with pytest.raises(ValueError, match="contains non-finite values"):
        train.load_checkpoint(model, optimizer, "cpu")

    assert torch.equal(model.transformer["wpe"].weight, original_weight)
    assert optimizer.param_groups[0]["lr"] == 0.01234
    assert torch.equal(torch.get_rng_state(), original_cpu_rng)
    current_numpy_rng = np.random.get_state()
    assert current_numpy_rng[0] == original_numpy_rng[0]
    assert np.array_equal(current_numpy_rng[1], original_numpy_rng[1])
    assert current_numpy_rng[2:] == original_numpy_rng[2:]


def test_load_checkpoint_rejects_malformed_rng_before_mutating_training_state(
    tmp_path, monkeypatch, preserve_global_rng_state
):
    config = GPTConfig(
        vocab_size=300,
        block_size=32,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config)
    optimizer = model.configure_optimizer(learning_rate=1e-3)
    checkpoint_path = tmp_path / "malformed-rng.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text('{"paired": true}', encoding="utf-8")
    monkeypatch.setattr(train, "CHECKPOINT_PATH", str(checkpoint_path))
    monkeypatch.setattr(train, "TOKENIZER_FILE", str(tokenizer_path))

    train.save_checkpoint(model, optimizer, step=4, val_loss=1.25)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint["model"]["transformer.wpe.weight"] = (
        checkpoint["model"]["transformer.wpe.weight"] + 1.0
    )
    checkpoint["optimizer"]["param_groups"][0]["lr"] = 0.5
    checkpoint["rng_state"]["numpy"]["bit_generator"] = "INVALID_GENERATOR"
    torch.save(checkpoint, checkpoint_path)

    original_weight = model.transformer["wpe"].weight.detach().clone()
    optimizer.param_groups[0]["lr"] = 0.01234
    original_cpu_rng = torch.get_rng_state().clone()
    original_numpy_rng = np.random.get_state()

    with pytest.raises(ValueError, match="Checkpoint NumPy RNG state is invalid"):
        train.load_checkpoint(model, optimizer, "cpu")

    assert torch.equal(model.transformer["wpe"].weight, original_weight)
    assert optimizer.param_groups[0]["lr"] == 0.01234
    assert torch.equal(torch.get_rng_state(), original_cpu_rng)
    current_numpy_rng = np.random.get_state()
    assert current_numpy_rng[0] == original_numpy_rng[0]
    assert np.array_equal(current_numpy_rng[1], original_numpy_rng[1])
    assert current_numpy_rng[2:] == original_numpy_rng[2:]


@pytest.mark.parametrize(
    ("step", "val_loss", "best_val_loss", "message"),
    [
        (-1, 1.0, 1.0, "step must be a non-negative integer"),
        (True, 1.0, 1.0, "step must be a non-negative integer"),
        (1, float("nan"), 1.0, "val_loss must be a finite number"),
        (1, 1.0, float("nan"), "best_val_loss must be a finite number"),
        (1, 1.0, 1.5, "best_val_loss cannot exceed the checkpoint val_loss"),
    ],
)
def test_save_checkpoint_rejects_invalid_scalar_metadata(
    tmp_path, monkeypatch, step, val_loss, best_val_loss, message
):
    model = GPT(GPTConfig(
        vocab_size=300,
        block_size=32,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    ))
    optimizer = model.configure_optimizer(learning_rate=1e-3)
    checkpoint_path = tmp_path / "checkpoint-invalid.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text('{"paired": true}', encoding="utf-8")
    monkeypatch.setattr(train, "CHECKPOINT_PATH", str(checkpoint_path))
    monkeypatch.setattr(train, "TOKENIZER_FILE", str(tokenizer_path))

    with pytest.raises(ValueError, match=message):
        train.save_checkpoint(
            model,
            optimizer,
            step=step,
            val_loss=val_loss,
            best_val_loss=best_val_loss,
        )

    assert not checkpoint_path.exists()


def test_legacy_checkpoint_without_rng_state_is_recognized():
    assert train.restore_rng_state(None) is False
    assert train.restore_rng_state({}) is False


@pytest.mark.parametrize("invalid_state", [[], 0, False, ""])
def test_restore_rng_state_rejects_non_mapping_payloads(invalid_state):
    with pytest.raises(ValueError, match="Checkpoint RNG state must be a dictionary"):
        train.restore_rng_state(invalid_state)



def test_pretraining_checkpoint_resume_restores_numpy_and_torch_rng(tmp_path, monkeypatch, preserve_global_rng_state):
    import numpy as np

    config = GPTConfig(
        vocab_size=300,
        block_size=32,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.1,
    )
    model = GPT(config)
    optimizer = model.configure_optimizer(learning_rate=1e-3)
    checkpoint_path = tmp_path / "resume-rng.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text('{"paired": true}', encoding="utf-8")
    monkeypatch.setattr(train, "CHECKPOINT_PATH", str(checkpoint_path))
    monkeypatch.setattr(train, "TOKENIZER_FILE", str(tokenizer_path))

    np.random.seed(1937)
    torch.manual_seed(9271)
    train.save_checkpoint(
        model, optimizer, step=4, val_loss=1.25, best_val_loss=0.75
    )

    # Add the deterministic mask buffers present in pre-optimization
    # checkpoints so the training-resume path exercises legacy compatibility.
    legacy_checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    # Keep the OrderedDict state-dict metadata intact while adding old buffers.
    for layer_index, block in enumerate(model.transformer["h"]):
        legacy_checkpoint["model"][
            f"transformer.h.{layer_index}.attn.mask"
        ] = block.attn.mask.float().clone()
    torch.save(legacy_checkpoint, checkpoint_path)

    expected_numpy = np.random.randint(0, 2**31, size=8).tolist()
    expected_torch = torch.randint(0, 2**31, (8,)).tolist()

    np.random.seed(4)
    torch.manual_seed(8)
    start_step, best_val_loss = train.load_checkpoint(model, optimizer, "cpu")

    assert start_step == 4
    assert best_val_loss == 0.75
    assert np.random.randint(0, 2**31, size=8).tolist() == expected_numpy
    assert torch.randint(0, 2**31, (8,)).tolist() == expected_torch



def test_validation_checkpoint_repeats_same_rng_draws_before_next_train_batch(
    tmp_path, monkeypatch, preserve_global_rng_state
):
    import numpy as np

    config = GPTConfig(
        vocab_size=300,
        block_size=32,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    model = GPT(config)
    optimizer = model.configure_optimizer(learning_rate=1e-3)
    checkpoint_path = tmp_path / "pre-validation.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer_path.write_text('{"paired": true}', encoding="utf-8")
    monkeypatch.setattr(train, "CHECKPOINT_PATH", str(checkpoint_path))
    monkeypatch.setattr(train, "TOKENIZER_FILE", str(tokenizer_path))

    np.random.seed(1024)
    torch.manual_seed(2048)
    pre_validation_state = train.capture_rng_state()

    # This is the validation work performed after the checkpoint boundary.
    expected_validation_batches = np.random.randint(0, 10_000, size=24).tolist()
    expected_next_train_batch = np.random.randint(0, 10_000, size=16).tolist()

    # Rewind to the state the checkpoint must preserve, then save the model.
    train.restore_rng_state(pre_validation_state)
    _ = np.random.randint(0, 10_000, size=24)
    train.save_checkpoint(
        model,
        optimizer,
        step=4,
        val_loss=1.25,
        rng_state=pre_validation_state,
    )

    np.random.seed(7)
    torch.manual_seed(9)
    train.load_checkpoint(model, optimizer, "cpu")

    repeated_validation = np.random.randint(0, 10_000, size=24).tolist()
    resumed_next_batch = np.random.randint(0, 10_000, size=16).tolist()

    assert repeated_validation == expected_validation_batches
    assert resumed_next_batch == expected_next_train_batch

def test_default_config_passes_finite_value_validation():
    from config import Config

    config = Config()
    config.validate()

    assert config.model.vocab_size == 2000
    assert config.train.max_iters > 0


def test_config_allows_documented_disabled_clipping_and_greedy_generation():
    from config import Config

    config = Config()
    config.train.grad_clip = 0.0
    config.generate.temperature = 0.0
    config.validate()

    parsed = get_config(build_arg_parser().parse_args(["--grad_clip", "0"]))
    assert parsed.train.grad_clip == 0.0


def test_config_rejects_negative_clipping_and_negative_temperature():
    from config import Config

    config = Config()
    config.train.grad_clip = -0.1
    with pytest.raises(ValueError, match="grad_clip cannot be negative"):
        config.validate()

    config = Config()
    config.generate.temperature = -0.1
    with pytest.raises(ValueError, match="temperature.*cannot be negative"):
        config.validate()


def test_zero_pretraining_seed_does_not_reset_numpy_or_torch_rng(preserve_global_rng_state):
    import numpy as np

    original_numpy_state = np.random.get_state()
    original_torch_state = torch.get_rng_state()
    try:
        np.random.seed(173)
        torch.manual_seed(271)
        expected_numpy = np.random.randint(0, 2**31, size=8).tolist()
        expected_torch = torch.randint(0, 2**31, (8,)).tolist()

        np.random.seed(173)
        torch.manual_seed(271)
        train.seed_training_rng(0)

        assert np.random.randint(0, 2**31, size=8).tolist() == expected_numpy
        assert torch.randint(0, 2**31, (8,)).tolist() == expected_torch
    finally:
        np.random.set_state(original_numpy_state)
        torch.set_rng_state(original_torch_state)


def test_positive_pretraining_seed_reinitializes_numpy_and_torch_rng(preserve_global_rng_state):
    import numpy as np

    original_numpy_state = np.random.get_state()
    original_torch_state = torch.get_rng_state()
    original_cuda_states = (
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    )
    try:
        train.seed_training_rng(419)
        expected_numpy = np.random.randint(0, 2**31, size=8).tolist()
        expected_torch = torch.randint(0, 2**31, (8,)).tolist()

        train.seed_training_rng(419)
        actual_numpy = np.random.randint(0, 2**31, size=8).tolist()
        actual_torch = torch.randint(0, 2**31, (8,)).tolist()

        assert actual_numpy == expected_numpy
        assert actual_torch == expected_torch
    finally:
        np.random.set_state(original_numpy_state)
        torch.set_rng_state(original_torch_state)
        if original_cuda_states is not None:
            torch.cuda.set_rng_state_all(original_cuda_states)



def test_config_save_load_round_trip_preserves_valid_settings(tmp_path):
    from config import Config

    original = Config()
    original.model.n_layer = 3
    original.train.max_iters = 500
    original.train.warmup_iters = 20
    original.train.lr_decay_iters = 500
    original.paths.checkpoint = "artifacts/custom.pt"

    path = tmp_path / "config.json"
    original.save(str(path))
    loaded = Config.load(str(path))

    assert loaded.to_dict() == original.to_dict()


def test_config_from_dict_rejects_invalid_training_values():
    from config import Config

    document = Config().to_dict()
    document["train"]["lr"] = -0.01

    with pytest.raises(ValueError, match="Invalid configuration document.*learning rates"):
        Config.from_dict(document)


def test_config_from_dict_rejects_missing_sections_and_non_objects():
    from config import Config

    with pytest.raises(ValueError, match="JSON object"):
        Config.from_dict([])

    document = Config().to_dict()
    del document["model"]
    with pytest.raises(ValueError, match="Invalid configuration document.*model"):
        Config.from_dict(document)



@pytest.mark.parametrize(
    ("section", "field", "value", "message"),
    [
        ("model", "n_layer", 1.5, "n_layer must be an integer"),
        ("train", "batch_size", True, "batch_size must be an integer"),
        ("train", "seed", 1.2, "seed must be an integer"),
        ("generate", "top_k", False, "top_k must be an integer"),
        ("model", "dropout", "0.1", "dropout must be numeric"),
        ("model", "bias", 1, "bias must be a boolean"),
        ("paths", "checkpoint", 12, "checkpoint path must be a string"),
    ],
)
def test_config_from_dict_rejects_values_with_wrong_field_types(
    section, field, value, message
):
    from config import Config

    document = Config().to_dict()
    document[section][field] = value
    with pytest.raises(ValueError, match=message):
        Config.from_dict(document)
