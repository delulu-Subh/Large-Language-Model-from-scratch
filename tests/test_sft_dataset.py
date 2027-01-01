import torch

from chat_format import encode_messages
from sft import AssistantOnlySFTDataset


class ByteTokenizer:
    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))


def test_dataset_masks_all_non_assistant_targets():
    examples = [{
        "messages": [
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "2 + 2?"},
            {"role": "assistant", "content": "4"},
        ]
    }]
    dataset = AssistantOnlySFTDataset(examples, ByteTokenizer(), block_size=256)
    assert len(dataset) == 1
    x, y = dataset[0]
    assert x.shape == (256,)
    assert y.shape == (256,)
    active_labels = y[y != -100].tolist()
    decoded = bytes(active_labels).decode("utf-8")
    assert decoded == "4<|end_of_turn|>"
    supervised_positions = torch.nonzero(y != -100, as_tuple=False).flatten()
    assert supervised_positions[0].item() > 0
    assert torch.all(y[supervised_positions[-1].item() + 1:] == -100)


def test_dataset_requires_assistant_targets():
    examples = [{
        "messages": [
            {"role": "user", "content": "Question without answer"}
        ]
    }]
    try:
        AssistantOnlySFTDataset(examples, ByteTokenizer(), block_size=128)
    except ValueError as exc:
        assert "No assistant training targets" in str(exc)
    else:
        raise AssertionError("Expected an error for user-only data")



def test_long_conversation_uses_overlapping_context_windows():
    class Tokenizer:
        def encode(self, text):
            return list(text.encode("utf-8"))

    examples = [{
        "messages": [
            {"role": "user", "content": "Question " * 60},
            {"role": "assistant", "content": "Answer " * 100},
        ]
    }]
    block_size = 128
    dataset = AssistantOnlySFTDataset(examples, Tokenizer(), block_size=block_size)

    assert len(dataset) > 2
    total_supervised_tokens = 0
    for input_ids, labels in dataset:
        assert input_ids.shape == (block_size,)
        assert labels.shape == (block_size,)
        assert torch.all(labels[labels != -100] >= 0)
        total_supervised_tokens += int((labels != -100).sum().item())

    encoded, supervised = encode_messages(Tokenizer(), examples[0]["messages"])
    expected_targets = sum(supervised[1:])
    assert total_supervised_tokens == expected_targets


def test_conversation_validation_split_is_deterministic_and_disjoint():
    from sft import split_examples

    examples = [
        {"messages": [{"role": "user", "content": str(index)}]}
        for index in range(20)
    ]
    train_a, val_a = split_examples(examples, val_split=0.2, seed=42)
    train_b, val_b = split_examples(examples, val_split=0.2, seed=42)

    assert train_a == train_b
    assert val_a == val_b
    assert not ({item["messages"][0]["content"] for item in train_a}
                & {item["messages"][0]["content"] for item in val_a})
    assert len(train_a) + len(val_a) == len(examples)

def test_conversation_validation_split_keeps_all_turns_from_a_tree_together():
    from sft import split_examples

    examples = [
        {
            "source": {"message_tree_id": tree},
            "messages": [{"role": "user", "content": f"{tree}-{turn}"}],
        }
        for tree in ("tree-a", "tree-b", "tree-c", "tree-d")
        for turn in range(3)
    ]
    train, validation = split_examples(examples, val_split=0.25, seed=17)
    train_trees = {item["source"]["message_tree_id"] for item in train}
    validation_trees = {item["source"]["message_tree_id"] for item in validation}

    assert train_trees.isdisjoint(validation_trees)
    assert len(train) + len(validation) == len(examples)
    assert len(validation) == 3
    assert len(train) == 9

