"""
model.py  —  GPT-style Transformer Language Model from scratch
==============================================================
What this file builds (bottom-up):

  1. CausalSelfAttention   – multi-head self-attention (tokens look left only)
  2. FeedForward           – the 2-layer MLP inside every transformer block
  3. TransformerBlock      – attention + FFN + two LayerNorms + residuals
  4. GPT                   – full model: embedding → N blocks → LM head

Every class and every line is commented in plain English.

Usage:
    from model import GPT, GPTConfig

    cfg   = GPTConfig(vocab_size=5000, n_layer=6, n_head=6, n_embd=384)
    model = GPT(cfg)

    # Forward pass (training):
    import torch
    x      = torch.randint(0, 5000, (2, 64))   # batch=2, seq_len=64
    logits, loss = model(x, targets=x)          # loss is cross-entropy

    # Generate text (inference):
    prompt = torch.zeros((1, 1), dtype=torch.long)
    tokens = model.generate(prompt, max_new_tokens=100)
"""

import math
from numbers import Integral, Real
import torch
import torch.nn as nn
from torch.nn import functional as F
from dataclasses import dataclass


# ---------------------------------------------------------------------------
# Configuration dataclass  —  all hyperparameters in one place
# ---------------------------------------------------------------------------

@dataclass
class GPTConfig:
    """
    All the knobs you can turn.  Defaults are a small "nano" model
    that can train on a laptop CPU.  Scale up for serious work.

    vocab_size  : how many tokens the tokenizer produces  (must match!)
    block_size  : maximum sequence length (context window)
    n_layer     : number of stacked transformer blocks
    n_head      : number of attention heads per block
    n_embd      : embedding dimension (must be divisible by n_head)
    dropout     : dropout probability (0 = off, 0.1–0.2 for training)
    bias        : whether to use bias in Linear layers and LayerNorm
    """
    vocab_size : int   = 256      # override with your tokenizer's vocab size
    block_size : int   = 256      # context window length
    n_layer    : int   = 6        # number of transformer blocks
    n_head     : int   = 6        # attention heads
    n_embd     : int   = 384      # embedding size  (384 / 6 heads = 64 per head)
    dropout    : float = 0.1
    bias       : bool  = True

    def __post_init__(self) -> None:
        """Reject invalid architecture values before PyTorch builds layers."""
        positive_dimensions = (
            "vocab_size",
            "block_size",
            "n_layer",
            "n_head",
            "n_embd",
        )
        for name in positive_dimensions:
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer")

        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head "
                f"({self.n_head})"
            )

        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, Real)
            or not math.isfinite(float(self.dropout))
            or not 0.0 <= float(self.dropout) < 1.0
        ):
            raise ValueError("dropout must be finite and in the interval [0, 1)")

        if not isinstance(self.bias, bool):
            raise ValueError("bias must be a boolean")


# ---------------------------------------------------------------------------
# 1.  Causal Self-Attention
# ---------------------------------------------------------------------------

class CausalSelfAttention(nn.Module):
    """
    Multi-Head Self-Attention with a causal (left-only) mask.

    "Causal" means: when predicting token at position t, the model
    is only allowed to look at positions 0 … t-1.  We enforce this
    by masking out future positions before the softmax.

    Inside, we split the embedding dimension into n_head "heads",
    each head independently computes attention, then we concatenate
    the results and project back to n_embd.

    Parameters per layer:
        c_attn  : 3 × n_embd × n_embd  (Q, K, V projections in one matrix)
        c_proj  : n_embd × n_embd       (output projection)
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()

        # Safety check: embedding size must be evenly divisible by heads
        assert config.n_embd % config.n_head == 0, \
            f"n_embd ({config.n_embd}) must be divisible by n_head ({config.n_head})"

        self.n_head  = config.n_head
        self.n_embd  = config.n_embd
        self.dropout = config.dropout

        # ── Q, K, V projections ──────────────────────────────────────
        # One big linear layer produces Q, K, V for all heads at once.
        # Input shape:  (batch, seq, n_embd)
        # Output shape: (batch, seq, 3 * n_embd)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)

        # ── Output projection ────────────────────────────────────────
        # After concatenating all heads, project back to n_embd.
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # ── Dropout layers ───────────────────────────────────────────
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # ── Causal mask ──────────────────────────────────────────────
        # A lower-triangular matrix of ones.  Position (i, j) is 1
        # if j <= i (i.e. token j is in the past of token i).
        # Keep it as a runtime buffer so it follows .to(device) without being
        # redundantly serialized into every model checkpoint.
        self.register_buffer(
            "mask",
            torch.tril(
                torch.ones(config.block_size, config.block_size, dtype=torch.bool)
            ).view(1, 1, config.block_size, config.block_size),
            persistent=False,
        )

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        use_cache: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]
    ):
        """Apply attention to new tokens, optionally reusing cached K/V tensors."""
        B, T, C = x.shape
        qkv = self.c_attn(x)
        q, k, v = qkv.split(self.n_embd, dim=2)

        head_dim = C // self.n_head
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        past_length = 0
        if past_key_value is not None:
            if (
                not isinstance(past_key_value, (tuple, list))
                or len(past_key_value) != 2
            ):
                raise ValueError(
                    "Attention cache entry must contain key and value tensors"
                )
            past_key, past_value = past_key_value
            if (
                not isinstance(past_key, torch.Tensor)
                or not isinstance(past_value, torch.Tensor)
                or past_key.ndim != 4
                or past_value.ndim != 4
                or past_key.shape != past_value.shape
            ):
                raise ValueError("Attention cache key/value tensors have invalid shapes")
            if (
                tuple(past_key.shape[:2]) != (B, self.n_head)
                or past_key.shape[-1] != head_dim
                or past_key.device != k.device
                or past_value.device != v.device
                or past_key.dtype != k.dtype
                or past_value.dtype != v.dtype
            ):
                raise ValueError(
                    "Attention cache dimensions, device or dtype do not match the input"
                )
            past_length = past_key.shape[-2]
            if past_length < 1:
                raise ValueError("Attention cache must contain at least one past token")
            k = torch.cat((past_key, k), dim=-2)
            v = torch.cat((past_value, v), dim=-2)

        total_length = past_length + T
        if total_length > self.mask.shape[-1]:
            raise ValueError("Cached sequence exceeds the model context window")

        dropout_p = self.dropout if self.training else 0.0
        if past_length == 0:
            # Let PyTorch select a fused causal-attention kernel when supported.
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=dropout_p,
                is_causal=True,
            )
        else:
            # For cached decoding, queries start at past_length. Use the
            # offset causal mask because SDPA's is_causal=True uses an
            # upper-left alignment for non-square query/key lengths.
            causal_mask = self.mask[:, :, past_length:total_length, :total_length]
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=causal_mask,
                dropout_p=dropout_p,
                is_causal=False,
            )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        y = self.resid_dropout(self.c_proj(y))

        if use_cache:
            return y, (k, v)
        return y

# ---------------------------------------------------------------------------
# 2.  Feed-Forward Network (FFN / MLP)
# ---------------------------------------------------------------------------

class FeedForward(nn.Module):
    """
    A simple 2-layer MLP applied to every token independently.

    Structure:
        Linear(n_embd → 4*n_embd) → GELU → Linear(4*n_embd → n_embd) → Dropout

    The 4× expansion is a GPT convention; the network learns non-linear
    combinations of features per token.  This is where the model stores
    most of its "knowledge" (factual associations, syntax patterns, etc.).

    GELU (Gaussian Error Linear Unit) is a smooth activation function
    that works slightly better than ReLU for transformers.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias),
            nn.Dropout(config.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# 3.  Transformer Block
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """
    One complete transformer block.

    Structure (Pre-LN variant, used by most modern GPTs):
        x = x + Attention(LayerNorm(x))    ← residual connection
        x = x + FFN(LayerNorm(x))          ← residual connection

    Residual connections ("x + ..."):
        Add the block's output back to its input.
        This gives gradients a direct highway back to early layers
        and prevents the vanishing-gradient problem.

    Pre-LN (LayerNorm before the sub-layer, not after):
        More stable training than the original "Post-LN" design.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.ffn  = FeedForward(config)

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        use_cache: bool = False,
    ) -> torch.Tensor | tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor]
    ]:
        attention_input = self.ln1(x)
        if use_cache:
            attention_output, present_key_value = self.attn(
                attention_input,
                past_key_value,
                use_cache=True,
            )
        else:
            attention_output = self.attn(attention_input, past_key_value)
        x = x + attention_output
        x = x + self.ffn(self.ln2(x))
        if use_cache:
            return x, present_key_value
        return x

# ---------------------------------------------------------------------------
# 4.  GPT  —  the full model
# ---------------------------------------------------------------------------

class GPT(nn.Module):
    """
    Full GPT-style language model.

    Architecture:
        token_embedding   : vocab_size → n_embd
        position_embedding: block_size → n_embd   (learned, not sinusoidal)
        drop              : embedding dropout
        blocks            : N × TransformerBlock
        ln_f              : final LayerNorm
        lm_head           : n_embd → vocab_size   (predicts the next token)

    The token and position embeddings are simply lookup tables.
    For position i, we look up a learned vector that encodes "I am at position i".
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config

        self.transformer = nn.ModuleDict({
            # Token embedding: maps each token ID to an n_embd-dim vector
            "wte": nn.Embedding(config.vocab_size, config.n_embd),
            # Position embedding: maps each position 0…block_size-1 to n_embd
            "wpe": nn.Embedding(config.block_size, config.n_embd),
            "drop": nn.Dropout(config.dropout),
            # Stack of transformer blocks
            "h": nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)]),
            # Final layer norm after all blocks
            "ln_f": nn.LayerNorm(config.n_embd, bias=config.bias),
        })

        # LM head: projects final embeddings to vocabulary logits (one per token)
        # We tie its weights to the token embedding matrix — a common trick
        # that reduces parameters and improves performance.
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer["wte"].weight = self.lm_head.weight   # weight tying

        # Initialise weights (important for stable training)
        self.apply(self._init_weights)

        # Scale both residual branches (attention and MLP) as in GPT-2.
        residual_std = 0.02 / math.sqrt(2 * config.n_layer)
        for block in self.transformer["h"]:
            nn.init.normal_(
                block.attn.c_proj.weight,
                mean=0.0,
                std=residual_std,
            )
            nn.init.normal_(
                block.ffn.net[2].weight,
                mean=0.0,
                std=residual_std,
            )

        print(f"GPT model: {self.num_parameters():,} parameters")

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        """
        Sensible default initialisations:
          - Linear layers: normal(0, 0.02)  — small random weights
          - Embeddings   : normal(0, 0.02)
          - Bias terms   : zero
        """
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        *,
        past_key_values: tuple[
            tuple[torch.Tensor, torch.Tensor], ...
        ] | None = None,
        use_cache: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor | None]
        | tuple[
            torch.Tensor,
            torch.Tensor | None,
            tuple[tuple[torch.Tensor, torch.Tensor], ...],
        ]
    ):
        """
        Args:
            idx     : (batch, seq_len)  integer token IDs
            targets : (batch, seq_len)  integer token IDs (the "correct" next tokens)
                      Pass None during inference (no loss computed).

        Returns:
            logits  : (batch, seq_len, vocab_size)  raw scores for each token
            loss    : scalar cross-entropy loss (None if targets not provided)

        During training targets = idx shifted by 1:
            if idx     = [A, B, C, D]
            targets    = [B, C, D, E]   (what the model should predict at each step)
        """
        if not isinstance(idx, torch.Tensor):
            raise TypeError("idx must be a torch.Tensor")
        if idx.ndim != 2:
            raise ValueError(
                f"idx must have shape (batch, sequence), got {tuple(idx.shape)}"
            )
        if idx.dtype not in (torch.int32, torch.int64):
            raise TypeError("idx must use an integer dtype (torch.int32 or torch.int64)")

        B, T = idx.shape
        if B < 1:
            raise ValueError("idx must contain at least one batch item")
        if T < 1:
            raise ValueError("idx must contain at least one token")
        if T > self.config.block_size:
            raise ValueError(
                f"Sequence length {T} exceeds block_size {self.config.block_size}"
            )

        if targets is not None:
            if not isinstance(targets, torch.Tensor):
                raise TypeError("targets must be a torch.Tensor")
            if targets.shape != idx.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match input "
                    f"shape {tuple(idx.shape)}"
                )
            if targets.dtype != torch.long:
                raise TypeError("targets must use torch.long dtype")
            if targets.device != idx.device:
                raise ValueError("targets and idx must be on the same device")
            if not torch.any(targets != -100):
                raise ValueError(
                    "targets contain no supervised positions; at least one "
                    "label must differ from the ignore index -100"
                )

        if not isinstance(use_cache, bool):
            raise TypeError("use_cache must be a boolean")
        if targets is not None and (use_cache or past_key_values is not None):
            raise ValueError("KV caching is available for inference without targets")
        if past_key_values is not None and not use_cache:
            raise ValueError("use_cache must be enabled when past_key_values are supplied")
        if use_cache and self.training:
            raise ValueError("KV caching requires the model to be in evaluation mode")

        past_length = 0
        if past_key_values is not None:
            if not isinstance(past_key_values, (tuple, list)):
                raise ValueError(
                    "past_key_values must be a sequence with one entry per layer"
                )
            if len(past_key_values) != self.config.n_layer:
                raise ValueError(
                    "past_key_values must contain one key/value pair per transformer layer"
                )
            for layer_index, pair in enumerate(past_key_values):
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(
                        f"KV cache entry {layer_index} must contain key and value tensors"
                    )
                key, value = pair
                if (
                    not isinstance(key, torch.Tensor)
                    or not isinstance(value, torch.Tensor)
                    or key.ndim != 4
                    or value.ndim != 4
                    or key.shape != value.shape
                ):
                    raise ValueError(
                        f"KV cache entry {layer_index} has invalid tensor shapes"
                    )
                expected_shape = (B, self.config.n_head)
                if (
                    tuple(key.shape[:2]) != expected_shape
                    or key.shape[-1] != self.config.n_embd // self.config.n_head
                    or key.device != idx.device
                    or value.device != idx.device
                ):
                    raise ValueError(
                        f"KV cache entry {layer_index} dimensions or device do not match the input"
                    )
                layer_past_length = key.shape[-2]
                if layer_past_length < 1:
                    raise ValueError("KV cache must contain at least one past token")
                if layer_index == 0:
                    past_length = layer_past_length
                elif layer_past_length != past_length:
                    raise ValueError("KV cache entries must have the same sequence length")

        if past_length + T > self.config.block_size:
            raise ValueError(
                f"Cached sequence length {past_length + T} exceeds block_size "
                f"{self.config.block_size}"
            )

        device = idx.device
        pos = torch.arange(
            past_length, past_length + T, dtype=torch.long, device=device
        )
        tok_emb = self.transformer["wte"](idx)
        pos_emb = self.transformer["wpe"](pos)
        x = self.transformer["drop"](tok_emb + pos_emb)

        present_key_values = []
        for layer_index, block in enumerate(self.transformer["h"]):
            past_key_value = (
                past_key_values[layer_index]
                if past_key_values is not None
                else None
            )
            if use_cache:
                x, present_key_value = block(
                    x,
                    past_key_value,
                    use_cache=True,
                )
                present_key_values.append(present_key_value)
            else:
                x = block(x)

        x = self.transformer["ln_f"](x)

        # ── LM head: project to vocabulary ───────────────────────────
        if targets is not None:
            # Training: compute logits for every position and calculate loss.
            logits = self.lm_head(x)                    # (B, T, vocab_size)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),     # (B*T, vocab_size)
                targets.reshape(-1),                     # (B*T,)
                ignore_index=-100,
            )
        else:
            # Inference: only compute logits for the last token (efficiency).
            logits = self.lm_head(x[:, [-1], :])        # (B, 1, vocab_size)
            loss   = None

        if use_cache:
            return logits, loss, tuple(present_key_values)
        return logits, loss

    @torch.no_grad()
    def forward_cached(
        self,
        idx: torch.Tensor,
        past_key_values: tuple[
            tuple[torch.Tensor, torch.Tensor], ...
        ] | None = None,
    ) -> tuple[
        torch.Tensor,
        tuple[tuple[torch.Tensor, torch.Tensor], ...],
    ]:
        """Run inference on new tokens and return reusable per-layer K/V state."""
        logits, _loss, cache = self(
            idx,
            past_key_values=past_key_values,
            use_cache=True,
        )
        return logits, cache

    # ------------------------------------------------------------------
    # Text generation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """
        Auto-regressively generate new tokens using cached inference when the
        model is in evaluation mode. The cache is rebuilt when the sliding
        context window reaches block_size so learned absolute positions retain
        the same semantics as full-prefix generation.
        """
        if isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError("max_new_tokens must be a non-negative integer")
        if isinstance(temperature, bool) or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if top_k is not None and (
            isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 0
        ):
            raise ValueError("top_k must be zero (disabled) or a positive integer")
        if top_k not in (None, 0) and top_k > self.config.vocab_size:
            raise ValueError("top_k cannot exceed the model vocabulary size")
        if eos_token_id is not None and (
            isinstance(eos_token_id, bool)
            or not isinstance(eos_token_id, int)
            or not 0 <= eos_token_id < self.config.vocab_size
        ):
            raise ValueError("eos_token_id must be within the model vocabulary")
        if max_new_tokens == 0:
            return idx
        if self.training:
            raise RuntimeError(
                "Generation requires model.eval() so dropout is disabled."
            )

        use_cache = True
        cached_logits = None
        past_key_values = None
        cached_context_length = 0
        if use_cache:
            initial_context = idx[:, -self.config.block_size:]
            cached_logits, past_key_values = self.forward_cached(initial_context)
            cached_context_length = initial_context.size(1)

        for generation_index in range(max_new_tokens):
            if use_cache:
                logits = cached_logits[:, -1, :]
            else:
                idx_cond = idx[:, -self.config.block_size:]
                logits, _ = self(idx_cond)
                logits = logits[:, -1, :]

            if temperature == 0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    top_indices = torch.topk(
                        logits, k=top_k, dim=-1
                    ).indices
                    keep = torch.zeros_like(logits, dtype=torch.bool)
                    keep.scatter_(dim=-1, index=top_indices, value=True)
                    logits = logits.masked_fill(~keep, float("-inf"))

                probabilities = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(
                    probabilities,
                    num_samples=1,
                )

            idx = torch.cat((idx, next_token), dim=1)
            if eos_token_id is not None and bool(
                torch.all(next_token == eos_token_id).item()
            ):
                break

            if use_cache and generation_index + 1 < max_new_tokens:
                if cached_context_length < self.config.block_size:
                    cached_logits, past_key_values = self.forward_cached(
                        next_token,
                        past_key_values,
                    )
                    cached_context_length += 1
                else:
                    # The original uncached path slides to the latest
                    # block_size tokens and resets their absolute positions.
                    # Rebuild rather than extending an over-length cache.
                    sliding_context = idx[:, -self.config.block_size:]
                    cached_logits, past_key_values = self.forward_cached(
                        sliding_context
                    )
                    cached_context_length = sliding_context.size(1)

        return idx

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def num_parameters(self, trainable_only: bool = True) -> int:
        """Count all trainable parameters, or all parameters when requested.

        This includes token embeddings, positional embeddings, attention and
        MLP weights, normalization parameters, and the language-model head.
        Tied parameters are counted according to PyTorch's parameter iterator.
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())

    def configure_optimizer(
        self,
        learning_rate: float,
        weight_decay: float = 0.1,
        betas: tuple[float, float] = (0.9, 0.95),
    ) -> torch.optim.AdamW:
        """
        Return an AdamW optimizer with weight decay applied only to
        weight matrices (not to biases or LayerNorm parameters).

        Why separate?  Biases and LayerNorm parameters are 1-D vectors;
        weight decay on them doesn't help regularisation and can hurt.
        """
        # Partition params into two groups
        decay_params    = [p for n, p in self.named_parameters()
                           if p.requires_grad and p.dim() >= 2]
        no_decay_params = [p for n, p in self.named_parameters()
                           if p.requires_grad and p.dim() < 2]

        optimizer = torch.optim.AdamW(
            [
                {"params": decay_params,    "weight_decay": weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=learning_rate,
            betas=betas,
        )
        return optimizer


# ---------------------------------------------------------------------------
# Quick sanity-check — run with:  python model.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)

    # Small config: trainable on a laptop CPU
    cfg = GPTConfig(
        vocab_size  = 512,
        block_size  = 64,
        n_layer     = 4,
        n_head      = 4,
        n_embd      = 128,
        dropout     = 0.0,   # off for quick test
    )

    model = GPT(cfg)
    print(model)
    print()

    # ── Forward pass ──────────────────────────────────────────────────
    x       = torch.randint(0, cfg.vocab_size, (2, 32))  # batch=2, seq=32
    targets = torch.randint(0, cfg.vocab_size, (2, 32))

    logits, loss = model(x, targets=targets)
    print(f"Logits shape : {logits.shape}")   # (2, 32, 512)
    print(f"Loss         : {loss.item():.4f}")  # should be ~ln(512) ≈ 6.24 at random init

    # ── Generate ───────────────────────────────────────────────────────
    prompt    = torch.zeros((1, 1), dtype=torch.long)   # token 0 as start
    generated = model.generate(prompt, max_new_tokens=20, temperature=1.0, top_k=10)
    print(f"Generated tokens: {generated[0].tolist()}")

    # ── Optimizer ─────────────────────────────────────────────────────
    opt = model.configure_optimizer(learning_rate=3e-4)
    print(f"Optimizer param groups: {len(opt.param_groups)}")
    print("\nAll checks passed ✓")