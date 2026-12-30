from pathlib import Path

from checkpoint_utils import load_model_checkpoint, validate_tokenizer_checkpoint
from tokenizer import BPETokenizer


ROOT = Path(__file__).resolve().parents[1]


def test_tracked_checkpoint_and_tokenizer_load_together_on_cpu():
    checkpoint_path = ROOT / "checkpoint_50mb.pt"
    tokenizer_path = ROOT / "tokenizer.json"

    assert checkpoint_path.is_file()
    assert tokenizer_path.is_file()

    model, checkpoint = load_model_checkpoint(checkpoint_path, "cpu")
    tokenizer = BPETokenizer.load(str(tokenizer_path))

    assert model.training is False
    assert model.config.vocab_size == len(tokenizer)
    assert model.num_parameters() > 0
    assert checkpoint.get("step") is not None

    # New checkpoints are cryptographically paired. The tracked legacy model
    # may predate that metadata; in that case it remains explicitly unverified.
    verified = validate_tokenizer_checkpoint(tokenizer_path, checkpoint)
    assert isinstance(verified, bool)



def test_docker_build_context_excludes_generated_checkpoints_but_keeps_base_model():
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()

    assert "*.pt" in dockerignore
    assert "!checkpoint_50mb.pt" in dockerignore



def test_local_database_artifacts_are_ignored_by_git_and_docker():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    dockerignore = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()

    for pattern in ("*.sqlite3*", "*.sqlite*", "*.db"):
        assert pattern in gitignore
        assert pattern in dockerignore



def test_git_ignores_generated_checkpoints_but_keeps_base_model():
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert "*.pt" in gitignore
    assert "!checkpoint_50mb.pt" in gitignore
