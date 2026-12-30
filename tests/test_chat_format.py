import pytest

from chat_format import (
    ASSISTANT_TOKEN,
    END_TURN_TOKEN,
    encode_messages,
    encode_prompt,
)


class ByteTokenizer:
    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, token_ids):
        return bytes(token_ids).decode("utf-8")


def test_only_assistant_content_and_end_marker_are_supervised():
    tokenizer = ByteTokenizer()
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Say hello."},
        {"role": "assistant", "content": "Hello."},
    ]
    token_ids, mask = encode_messages(tokenizer, messages)
    decoded = tokenizer.decode(token_ids)
    assistant_start = decoded.index(ASSISTANT_TOKEN)
    assistant_end = decoded.index(END_TURN_TOKEN) + len(END_TURN_TOKEN)
    supervised_text = "".join(
        chr(token) for token, keep in zip(token_ids, mask) if keep
    )

    assert not any(mask[:assistant_start])
    assert supervised_text == "Hello." + END_TURN_TOKEN
    assert any(mask[assistant_start:assistant_end])


def test_generation_prompt_ends_with_open_assistant_header():
    tokenizer = ByteTokenizer()
    prompt = encode_prompt(
        tokenizer, [{"role": "user", "content": "What is 2 + 2?"}]
    )
    assert tokenizer.decode(prompt).endswith(ASSISTANT_TOKEN + "\n")


def test_rejects_system_message_after_conversation_starts():
    with pytest.raises(ValueError, match="only allowed as the first"):
        encode_messages(
            ByteTokenizer(),
            [
                {"role": "user", "content": "Hi"},
                {"role": "system", "content": "Late system message"},
            ],
        )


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
