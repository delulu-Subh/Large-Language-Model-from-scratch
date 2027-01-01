import json

import torch
import pytest

from checkpoint_utils import (
    load_model_checkpoint,
    sha256_file,
    validate_tokenizer_checkpoint,
)
from model import GPT, GPTConfig
from sft import build_parser, train, validate_training_args
from tokenizer import BPETokenizer


def test_one_step_sft_saves_loadable_assistant_checkpoint(tmp_path, monkeypatch, preserve_global_rng_state):
    corpus = (
        "Explain Python lists and dictionaries. "
        "A list is ordered and mutable. "
        "A dictionary maps keys to values. "
        "MiniGPT assistant instruction fine tuning. "
    ) * 40
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    config = GPTConfig(
        vocab_size=len(tokenizer),
        block_size=128,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    torch.manual_seed(11)
    base_model = GPT(config)
    checkpoint_path = tmp_path / "base.pt"
    torch.save({
        "step": 0,
        "val_loss": 5.0,
        "model": base_model.state_dict(),
        "config": {
            "vocab_size": config.vocab_size,
            "block_size": config.block_size,
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "dropout": config.dropout,
            "bias": config.bias,
        },
    }, checkpoint_path)

    records = [
        {
            "messages": [
                {"role": "system", "content": "Answer briefly and accurately."},
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        }
        for question, answer in [
            ("What is a list?", "A list is an ordered, mutable collection."),
            ("What is a dictionary?", "A dictionary stores key and value pairs."),
            ("What is a tuple?", "A tuple is an ordered, immutable collection."),
            ("What is a loop?", "A loop repeats a block of code."),
        ]
    ]
    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    output_path = tmp_path / "sft.pt"

    args = build_parser().parse_args([])
    args.checkpoint = str(checkpoint_path)
    args.tokenizer = str(tokenizer_path)
    args.dataset = str(dataset_path)
    args.output = str(output_path)
    args.steps = 2
    args.batch_size = 2
    args.learning_rate = 1e-3
    args.eval_interval = 1
    args.eval_batches = 5
    args.log_interval = 1
    args.val_split = 0.25
    args.seed = 7
    args.device = "cpu"

    original_clip_grad_norm = torch.nn.utils.clip_grad_norm_
    strict_gradient_checks = []

    def capture_strict_gradient_check(parameters, max_norm, **kwargs):
        strict_gradient_checks.append(kwargs.get("error_if_nonfinite"))
        return original_clip_grad_norm(parameters, max_norm, **kwargs)

    monkeypatch.setattr(
        torch.nn.utils, "clip_grad_norm_", capture_strict_gradient_check
    )
    train(args)

    assert strict_gradient_checks and all(strict_gradient_checks)
    assert output_path.is_file()
    fine_tuned, metadata = load_model_checkpoint(output_path, "cpu")
    assert fine_tuned.config.vocab_size == len(tokenizer)
    assert metadata["step"] in {1, 2}
    assert metadata["training"]["method"] == "assistant_only_sft"
    assert metadata["training"]["dataset_sha256"] == sha256_file(dataset_path)
    assert metadata["training"]["training_config"]["steps"] == 2
    assert metadata["training"]["training_config"]["batch_size"] == 2
    assert metadata["training"]["train_conversations"] == 3
    assert metadata["training"]["validation_conversations"] == 1
    assert metadata["training"]["supervised_blocks"] >= 3
    assert metadata["tokenizer_sha256"] == sha256_file(tokenizer_path)
    assert validate_tokenizer_checkpoint(tokenizer_path, metadata) is True

    saved_step = metadata["step"]
    args.steps = saved_step + 1
    args.resume = True

    import sft as sft_module
    monkeypatch.setattr(sft_module, "evaluate", lambda *unused: 0.0)
    train(args)

    resumed_model, resumed_metadata = load_model_checkpoint(output_path, "cpu")
    assert resumed_model.config == fine_tuned.config
    assert resumed_metadata["step"] == saved_step + 1
    assert resumed_metadata["training"]["training_config"]["steps"] == saved_step + 1
    assert resumed_metadata["training"]["base_checkpoint_sha256"] == sha256_file(checkpoint_path)


def test_sft_resume_rejects_changed_dataset_before_training(
    tmp_path, monkeypatch, preserve_global_rng_state
):
    corpus = (
        "Explain Python lists and dictionaries. "
        "A list is ordered and mutable. "
        "A dictionary maps keys to values. "
        "MiniGPT assistant instruction fine tuning. "
    ) * 40
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    config = GPTConfig(
        vocab_size=len(tokenizer),
        block_size=128,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    torch.manual_seed(11)
    base_model = GPT(config)
    checkpoint_path = tmp_path / "base.pt"
    torch.save({
        "step": 0,
        "val_loss": 5.0,
        "model": base_model.state_dict(),
        "config": {
            "vocab_size": config.vocab_size,
            "block_size": config.block_size,
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "dropout": config.dropout,
            "bias": config.bias,
        },
    }, checkpoint_path)

    records = [
        {
            "messages": [
                {"role": "system", "content": "Answer briefly and accurately."},
                {"role": "user", "content": f"Question {index}?"},
                {"role": "assistant", "content": f"Answer {index}."},
            ]
        }
        for index in range(4)
    ]
    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    output_path = tmp_path / "sft.pt"
    args = build_parser().parse_args([])
    args.checkpoint = str(checkpoint_path)
    args.tokenizer = str(tokenizer_path)
    args.dataset = str(dataset_path)
    args.output = str(output_path)
    args.steps = 2
    args.batch_size = 2
    args.eval_interval = 1
    args.eval_batches = 5
    args.log_interval = 1
    args.val_split = 0.25
    args.seed = 7
    args.device = "cpu"

    import sft as sft_module
    monkeypatch.setattr(sft_module, "evaluate", lambda *unused: 0.0)
    train(args)

    args.resume = True
    dataset_path.write_text(
        dataset_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dataset fingerprint"):
        train(args)


def test_sft_resume_matches_uninterrupted_training(
    tmp_path, monkeypatch, preserve_global_rng_state
):
    import sft as sft_module

    corpus = (
        "Python lists store ordered values. "
        "Dictionaries map keys to values. "
        "Tuples are immutable sequences. "
        "MiniGPT assistant fine-tuning resume test. "
    ) * 40
    tokenizer = BPETokenizer()
    tokenizer.train(corpus, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    config = GPTConfig(
        vocab_size=len(tokenizer),
        block_size=128,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.1,
    )
    torch.manual_seed(11)
    base_model = GPT(config)
    checkpoint_path = tmp_path / "base.pt"
    torch.save({
        "step": 0,
        "val_loss": 5.0,
        "model": base_model.state_dict(),
        "config": {
            "vocab_size": config.vocab_size,
            "block_size": config.block_size,
            "n_layer": config.n_layer,
            "n_head": config.n_head,
            "n_embd": config.n_embd,
            "dropout": config.dropout,
            "bias": config.bias,
        },
    }, checkpoint_path)

    records = [
        {
            "messages": [
                {"role": "system", "content": "Be concise and accurate."},
                {"role": "user", "content": f"Question {index}?"},
                {"role": "assistant", "content": f"Answer {index}."},
            ]
        }
        for index in range(4)
    ]
    dataset_path = tmp_path / "train.jsonl"
    dataset_path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )

    original_sample_batch = sft_module._sample_batch

    def make_args(output_path, steps, resume=False):
        args = build_parser().parse_args([])
        args.checkpoint = str(checkpoint_path)
        args.tokenizer = str(tokenizer_path)
        args.dataset = str(dataset_path)
        args.output = str(output_path)
        args.steps = steps
        args.batch_size = 2
        args.learning_rate = 1e-3
        args.weight_decay = 0.01
        args.eval_interval = 1
        args.eval_batches = 5
        args.log_interval = 1
        args.val_split = 0.25
        args.seed = 7
        args.device = "cpu"
        args.resume = resume
        return args

    def set_validation_losses(values):
        losses = iter(values)
        monkeypatch.setattr(
            sft_module,
            "evaluate",
            lambda *unused: next(losses),
        )

    full_output = tmp_path / "full.pt"
    set_validation_losses([4.0, 3.0, 4.0, 2.0])
    train(make_args(full_output, steps=4))

    resumed_output = tmp_path / "resumed.pt"
    set_validation_losses([4.0, 3.0, 4.0])
    train(make_args(resumed_output, steps=3))

    # Step three has a worse validation loss: --output must still hold the
    # step-two best model, while the sidecar keeps the latest step-three state.
    best_before_resume = torch.load(
        resumed_output, map_location="cpu", weights_only=True
    )
    recovery_path = resumed_output.with_name(".resumed.pt.resume.pt")
    latest_before_resume = torch.load(
        recovery_path, map_location="cpu", weights_only=True
    )
    assert best_before_resume["step"] == 2
    assert latest_before_resume["step"] == 3
    assert latest_before_resume["best_val_loss"] == 3.0

    set_validation_losses([2.0])
    train(make_args(resumed_output, steps=4, resume=True))

    full_checkpoint = torch.load(
        full_output, map_location="cpu", weights_only=True
    )
    resumed_checkpoint = torch.load(
        resumed_output, map_location="cpu", weights_only=True
    )
    assert full_checkpoint["step"] == resumed_checkpoint["step"] == 4
    assert full_checkpoint["val_loss"] == resumed_checkpoint["val_loss"] == 2.0
    assert full_checkpoint["best_val_loss"] == resumed_checkpoint["best_val_loss"] == 2.0

    full_model = full_checkpoint["model"]
    resumed_model = resumed_checkpoint["model"]
    assert full_model.keys() == resumed_model.keys()
    for name in full_model:
        assert torch.equal(full_model[name], resumed_model[name]), name

    full_optimizer = full_checkpoint["optimizer"]
    resumed_optimizer = resumed_checkpoint["optimizer"]
    assert full_optimizer["param_groups"] == resumed_optimizer["param_groups"]
    assert full_optimizer["state"].keys() == resumed_optimizer["state"].keys()
    for parameter_id, full_state in full_optimizer["state"].items():
        resumed_state = resumed_optimizer["state"][parameter_id]
        assert full_state.keys() == resumed_state.keys()
        for name, value in full_state.items():
            other = resumed_state[name]
            if isinstance(value, torch.Tensor):
                assert torch.equal(value, other), (parameter_id, name)
            else:
                assert value == other, (parameter_id, name)

    assert torch.equal(
        full_checkpoint["rng_state"]["torch_cpu"],
        resumed_checkpoint["rng_state"]["torch_cpu"],
    )

    # A new run must delete a stale recovery file before doing any training.
    from sft import _sft_resume_checkpoint_path

    stale_output = tmp_path / "stale.pt"
    stale_sidecar = _sft_resume_checkpoint_path(stale_output)
    stale_sidecar.write_bytes(b"stale recovery state")
    monkeypatch.setattr(
        sft_module,
        "_sample_batch",
        lambda *unused: (_ for _ in ()).throw(RuntimeError("stop before first batch")),
    )
    set_validation_losses([])
    with pytest.raises(RuntimeError, match="stop before first batch"):
        train(make_args(stale_output, steps=1))
    assert not stale_sidecar.exists()

    # Simulate a crash after the latest-state sidecar is saved but before the
    # first best-checkpoint artifact can be written.
    crash_output = tmp_path / "sidecar-only.pt"
    recovery_path = _sft_resume_checkpoint_path(crash_output)
    import checkpoint_utils

    original_save = checkpoint_utils.save_checkpoint_atomic

    def fail_first_best_write(payload, destination):
        if str(destination) == str(crash_output):
            raise OSError("simulated interruption before best checkpoint write")
        return original_save(payload, destination)

    monkeypatch.setattr(
        checkpoint_utils, "save_checkpoint_atomic", fail_first_best_write
    )
    monkeypatch.setattr(sft_module, "_sample_batch", original_sample_batch)
    set_validation_losses([4.0])
    with pytest.raises(OSError, match="simulated interruption"):
        train(make_args(crash_output, steps=1))
    assert not crash_output.exists()
    assert recovery_path.is_file()

    # --resume must accept the sidecar alone and promote it to --output before
    # taking another optimizer step.
    resume_args = make_args(crash_output, steps=2, resume=True)
    from sft import validate_training_args
    validate_training_args(resume_args)

    promotion_observed = []

    def check_promotion_before_training(*args):
        assert crash_output.is_file()
        recovered = torch.load(
            crash_output, map_location="cpu", weights_only=True
        )
        assert recovered["step"] == 1
        assert recovered["val_loss"] == 4.0
        promotion_observed.append(True)
        return original_sample_batch(*args)

    monkeypatch.setattr(
        checkpoint_utils, "save_checkpoint_atomic", original_save
    )
    monkeypatch.setattr(
        sft_module, "_sample_batch", check_promotion_before_training
    )
    set_validation_losses([2.0])
    train(resume_args)
    assert promotion_observed == [True]
    assert torch.load(
        crash_output, map_location="cpu", weights_only=True
    )["step"] == 2


def test_sft_gradient_clipping_rejects_non_finite_gradients():
    model = torch.nn.Linear(2, 2)
    model.weight.grad = torch.full_like(model.weight, float("inf"))
    model.bias.grad = torch.zeros_like(model.bias)

    with pytest.raises(RuntimeError, match="non-finite"):
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            1.0,
            error_if_nonfinite=True,
        )


def test_sft_argument_validation_rejects_invalid_intervals_and_numbers():
    parser = build_parser()
    invalid_cases = [
        (["--log-interval", "0"], "log_interval"),
        (["--eval-interval", "0"], "eval_interval"),
        (["--val-split", "1.0"], "val_split"),
        (["--learning-rate", "nan"], "learning_rate"),
        (["--weight-decay", "-0.1"], "weight_decay"),
        (["--grad-clip", "0"], "grad_clip"),
        (["--device", "tpu"], "device must be one of"),
    ]
    for arguments, expected in invalid_cases:
        with pytest.raises(ValueError, match=expected):
            validate_training_args(parser.parse_args(arguments))


def test_sft_argument_validation_rejects_unavailable_accelerator(monkeypatch):
    parser = build_parser()
    args = parser.parse_args(["--device", "cuda"])
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA was requested"):
        validate_training_args(args)



@pytest.mark.parametrize("input_field", ["checkpoint", "tokenizer", "dataset"])
def test_sft_rejects_output_path_that_would_overwrite_an_input(input_field):
    args = build_parser().parse_args([])
    args.output = getattr(args, input_field)

    with pytest.raises(
        ValueError,
        match=f"output path must be different from the {input_field} path",
    ):
        validate_training_args(args)


def test_sft_rejects_existing_directory_as_output(tmp_path):
    args = build_parser().parse_args([])
    args.output = str(tmp_path)

    with pytest.raises(ValueError, match="output must be a file path"):
        validate_training_args(args)


def test_sft_argument_validation_rejects_negative_or_non_integer_seed():
    parser = build_parser()

    negative = parser.parse_args(["--seed", "-1"])
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        validate_training_args(negative)

    non_integer = parser.parse_args([])
    non_integer.seed = True
    with pytest.raises(ValueError, match="seed must be a non-negative integer"):
        validate_training_args(non_integer)
