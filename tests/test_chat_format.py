import pytest

from chat_format import encode_messages


class ByteTokenizer:
    def encode(self, text):
        return list(text.encode("utf-8"))


@pytest.mark.parametrize(
    "messages",
    [
        [
            {"role": "user", "content": "Hi"},
            {"role": "user", "content": "Again"},
        ],
        [
            {"role": "assistant", "content": "Unprompted"},
        ],
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
            {"role": "assistant", "content": "Another answer"},
        ],
    ],
)
def test_rejects_invalid_turn_order(messages):
    with pytest.raises(ValueError, match="expected role"):
        encode_messages(ByteTokenizer(), messages)
