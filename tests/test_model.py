import torch

from model import GPT, GPTConfig


def tiny_model():
    config = GPTConfig(
        vocab_size=300,
        block_size=16,
        n_layer=1,
        n_head=2,
        n_embd=8,
        dropout=0.0,
    )
    return GPT(config)


def test_model_forward_shapes_and_loss():
    model = tiny_model()
    tokens = torch.randint(0, 300, (2, 8))
    targets = torch.randint(0, 300, (2, 8))
    logits, loss = model(tokens, targets=targets)
    assert logits.shape == (2, 8, 300)
    assert loss is not None and torch.isfinite(loss)


def test_model_loss_supports_masked_labels():
    model = tiny_model()
    tokens = torch.randint(0, 300, (2, 8))
    targets = torch.full((2, 8), -100, dtype=torch.long)
    targets[:, -1] = torch.randint(0, 300, (2,))
    _, loss = model(tokens, targets=targets)
    assert loss is not None and torch.isfinite(loss)


def test_causal_attention_does_not_depend_on_future_tokens():
    torch.manual_seed(7)
    model = tiny_model().eval()
    left = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    right = torch.tensor([[1, 2, 3, 90, 91, 92, 93, 94]])
    left_logits, _ = model(left, targets=left)
    right_logits, _ = model(right, targets=right)
    assert torch.allclose(left_logits[:, :3], right_logits[:, :3], atol=1e-6)


def test_generation_never_exceeds_model_context_window():
    model = tiny_model().eval()
    prompt = torch.tensor([[1, 2, 3]])
    generated = model.generate(prompt, max_new_tokens=20, top_k=5)
    assert generated.shape == (1, 23)
    assert generated.shape[1] > model.config.block_size
