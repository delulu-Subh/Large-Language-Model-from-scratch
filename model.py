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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (batch_size, seq_len, n_embd)
        Returns:
            y : (batch_size, seq_len, n_embd)  — same shape
        """
        B, T, C = x.shape   # batch, sequence length, embedding dim

        # ── Step 1: Compute Q, K, V for all heads at once ────────────
        # c_attn maps each token's embedding to [Q | K | V]
        qkv = self.c_attn(x)                    # (B, T, 3*C)
        q, k, v = qkv.split(self.n_embd, dim=2) # each: (B, T, C)

        # ── Step 2: Reshape for multi-head attention ─────────────────
        # Split C into (n_head, head_dim) and transpose so the shape
        # becomes (B, n_head, T, head_dim).
        # Each head independently processes head_dim features.
        head_dim = C // self.n_head
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)  # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)

        # ── Step 3: Scaled dot-product attention ─────────────────────
        # Attention score: how much should token i attend to token j?
        #   score(i,j) = (Q[i] · K[j]) / sqrt(head_dim)
        # The 1/sqrt(head_dim) scaling prevents the dot products from
        # getting too large (which would push softmax into saturation).

        scale = 1.0 / math.sqrt(head_dim)
        att = (q @ k.transpose(-2, -1)) * scale  # (B, nh, T, T)

        # ── Step 4: Apply causal mask ────────────────────────────────
        # Fill future positions with -inf so softmax gives them 0 weight.
        att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))

        # ── Step 5: Softmax → attention weights ──────────────────────
        att = F.softmax(att, dim=-1)   # (B, nh, T, T)  — rows sum to 1
        att = self.attn_dropout(att)

        # ── Step 6: Weighted sum of values ───────────────────────────
        # For each query token, take a weighted combination of all value vectors.
        y = att @ v                            # (B, nh, T, head_dim)

        # ── Step 7: Re-assemble all heads ────────────────────────────
        # Transpose back and merge the head dimension → (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        # ── Step 8: Output projection ────────────────────────────────
        y = self.resid_dropout(self.c_proj(y))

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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Attention sub-layer with residual
        x = x + self.attn(self.ln1(x))
        # Feed-forward sub-layer with residual
        x = x + self.ffn(self.ln2(x))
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

        # Scale down the residual projections at init (GPT-2 trick)
        for name, param in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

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
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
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

        device = idx.device

        # ── Embeddings ────────────────────────────────────────────────
        # Position indices: [0, 1, 2, ..., T-1]
        pos = torch.arange(T, dtype=torch.long, device=device)  # (T,)

        tok_emb = self.transformer["wte"](idx)   # (B, T, n_embd)
        pos_emb = self.transformer["wpe"](pos)   # (T, n_embd) — broadcasts over B
        x = self.transformer["drop"](tok_emb + pos_emb)

        # ── Transformer blocks ────────────────────────────────────────
        for block in self.transformer["h"]:
            x = block(x)

        # ── Final LayerNorm ───────────────────────────────────────────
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

        return logits, loss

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
    ) -> torch.Tensor:
        """
        Auto-regressively generate new tokens given a prompt.

        Args:
            idx            : (1, T)  prompt token IDs
            max_new_tokens : how many tokens to generate
            temperature    : zero selects deterministic greedy argmax; positive
                             values scale the sampling distribution.
            top_k          : positive values keep the top-k tokens; zero/None
                             disables top-k filtering.

        Returns:
            idx : (1, T + max_new_tokens)  prompt + generated tokens

        How it works:
            For each new token:
              1. Feed the current sequence through the model → logits
              2. Look at only the last token's logits (next-token prediction)
              3. Use argmax at temperature zero, otherwise scale logits.
              4. (Optional) keep only top-k logits.
              5. Sample from the filtered distribution.
              6. Append the token and repeat.
        """
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens must be non-negative")
        if not math.isfinite(temperature) or temperature < 0:
            raise ValueError("temperature must be finite and non-negative")
        if top_k is not None and top_k < 0:
            raise ValueError("top_k must be zero (disabled) or positive")

        for _ in range(max_new_tokens):

            # Truncate to block_size if the sequence grew too long
            idx_cond = idx if idx.size(1) <= self.config.block_size \
                       else idx[:, -self.config.block_size:]

            # Forward pass — no targets → no loss
            logits, _ = self(idx_cond)          # logits: (1, 1, vocab_size)
            logits = logits[:, -1, :]           # just the last position: (1, vocab_size)

            if temperature == 0:
                # Temperature zero is deterministic greedy decoding.
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                # Temperature scaling sharpens or flattens the distribution.
                logits = logits / temperature

                # Top-k filtering: zero out everything outside the top-k.
                if top_k:
                    top_values, _ = torch.topk(
                        logits, min(top_k, logits.size(-1))
                    )
                    logits[logits < top_values[:, [-1]]] = float("-inf")

                probabilities = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(
                    probabilities, num_samples=1
                )

            # Append to the running sequence
            idx = torch.cat([idx, next_token], dim=1)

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