import json

import torch

from checkpoint_utils import load_model_checkpoint
from model import GPT, GPTConfig
from sft import build_parser, train
from tokenizer import BPETokenizer


def test_one_step_sft_saves_loadable_assistant_checkpoint(tmp_path):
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

    train(args)

    assert output_path.is_file()
    fine_tuned, metadata = load_model_checkpoint(output_path, "cpu")
    assert fine_tuned.config.vocab_size == len(tokenizer)
    assert metadata["step"] in {1, 2}
    assert metadata["training"]["method"] == "assistant_only_sft"
    assert metadata["training"]["train_conversations"] == 3
    assert metadata["training"]["validation_conversations"] == 1
    assert metadata["training"]["supervised_blocks"] >= 3
    from checkpoint_utils import sha256_file, validate_tokenizer_checkpoint
    assert metadata["tokenizer_sha256"] == sha256_file(tokenizer_path)
    assert validate_tokenizer_checkpoint(tokenizer_path, metadata) is True
