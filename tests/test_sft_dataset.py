import torch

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
