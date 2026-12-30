from types import SimpleNamespace

import torch
from torch import nn

from generate import generate_streaming


class ByteTokenizer:
    def __init__(self):
        self.vocab = {index: bytes([index]) for index in range(256)}

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, token_ids):
        return bytes(token_ids).decode("utf-8", errors="replace")


class ScriptedModel(nn.Module):
    def __init__(self, output):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(block_size=128)
        self.output_ids = list(output.encode("utf-8"))
        self.index = 0

    def forward(self, input_ids):
        token = self.output_ids[self.index]
        self.index += 1
        logits = torch.full(
            (input_ids.shape[0], 1, 256),
            -1000.0,
            device=input_ids.device,
        )
        logits[:, :, token] = 1000.0
        return logits, None


def test_streaming_generation_preserves_multibyte_utf8(capsys):
    generated_text = "नमस्ते — 東京 🙂"
    model = ScriptedModel(generated_text)
    tokenizer = ByteTokenizer()

    generate_streaming(
        model,
        tokenizer,
        prompt="Prompt: ",
        max_tokens=len(model.output_ids),
        temperature=1.0,
        top_k=1,
    )

    assert capsys.readouterr().out == "Prompt: " + generated_text + "\n"
