import pytest

from chat_format import (
    ASSISTANT_TOKEN,
    END_TURN_TOKEN,
    encode_messages,
    encode_prompt,
    escape_content_markers,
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



@pytest.mark.parametrize(
    "marker",
    [
        "<|system|>",
        "<|user|>",
        "<|assistant|>",
        "<|end|>",
        "<|end_of_turn|>",
    ],
)
def test_structural_markers_inside_user_content_are_escaped(marker):
    tokenizer = ByteTokenizer()
    token_ids, loss_mask = encode_messages(
        tokenizer,
        [{"role": "user", "content": f"Please print this literal marker: {marker}"}],
    )
    decoded = tokenizer.decode(token_ids)
    escaped_content = escape_content_markers(
        f"Please print this literal marker: {marker}"
    )

    assert escaped_content in decoded
    expected_structural_occurrences = int(marker in {"<|user|>", "<|end|>"})
    assert decoded.count(marker) == expected_structural_occurrences
    assert not any(loss_mask)


def test_structural_markers_inside_assistant_content_are_supervised_as_escaped_text():
    tokenizer = ByteTokenizer()
    marker = "<|end_of_turn|>"
    token_ids, loss_mask = encode_messages(
        tokenizer,
        [
            {"role": "user", "content": "What does this marker mean?"},
            {"role": "assistant", "content": f"It is written as {marker} in examples."},
        ],
    )
    decoded = tokenizer.decode(token_ids)
    supervised_text = "".join(
        chr(token) for token, keep in zip(token_ids, loss_mask) if keep
    )

    assert r"<\|end_of_turn|>" in supervised_text
    assert decoded.count(END_TURN_TOKEN) == 1
    assert supervised_text.count(END_TURN_TOKEN) == 1


def test_content_marker_escaping_is_idempotent_for_escaped_text():
    already_escaped = r"The literal token is <\|assistant|>."
    assert escape_content_markers(already_escaped) == already_escaped
