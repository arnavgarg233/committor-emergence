"""Small byte-level GPT decoder."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import LMConfig
from .cuda_determinism import configure_determinism, math_sdpa

_KNOWN_VOCAB_KINDS = ("byte", "bpe", "token")


def resolve_vocab_size(cfg) -> int:
    """Vocabulary size for a GPT config."""
    kind = getattr(cfg, "vocab_kind", "byte")
    if kind not in _KNOWN_VOCAB_KINDS:
        raise ValueError(f"unsupported vocab_kind {kind!r}; expected one of {_KNOWN_VOCAB_KINDS}")
    explicit = getattr(cfg, "vocab_size", None)
    if kind == "byte":
        if explicit is not None and int(explicit) != 256:
            raise ValueError("vocab_kind='byte' is fixed at vocab_size=256")
        return 256
    if explicit is None:
        raise ValueError(f"vocab_kind={kind!r} requires a cfg.vocab_size field")
    if int(explicit) < 2:
        raise ValueError(f"vocab_size must be >= 2, got {explicit}")
    return int(explicit)


class CausalSelfAttention(nn.Module):
    """Causal multi-head attention using the math SDPA backend on CUDA."""

    def __init__(self, d_model: int, n_head: int, ctx: int):
        super().__init__()
        if d_model % n_head:
            raise ValueError(f"d_model={d_model} must be divisible by n_head={n_head}")
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ctx = ctx

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, time, channels = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)

        def heads(tensor):
            return tensor.view(batch, time, self.n_head, self.head_dim).transpose(1, 2)

        q, k, v = heads(q), heads(k), heads(v)
        with math_sdpa(q):
            mixed = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        mixed = mixed.transpose(1, 2).contiguous().view(batch, time, channels)
        return self.proj(mixed)


class DecoderBlock(nn.Module):
    """Pre-norm attention block with a four-times-width GELU MLP."""

    def __init__(self, d_model: int, n_head: int, ctx: int, d_mlp: int = None):
        super().__init__()
        self.ln_attn = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, ctx)
        self.ln_mlp = nn.LayerNorm(d_model)
        d_mlp = 4 * d_model if d_mlp is None else d_mlp
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_mlp),
            nn.GELU(approximate="none"),
            nn.Linear(d_mlp, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_attn(x))
        return x + self.mlp(self.ln_mlp(x))


class ByteGPT(nn.Module):
    """Tied-embedding causal decoder over a byte (256) or token vocabulary."""

    vocab_size = 256
    dropout = 0.0

    def __init__(self, cfg):
        super().__init__()
        if cfg.task != "lm" or cfg.arch != "gpt":
            raise ValueError("ByteGPT requires task='lm' and arch='gpt'")
        if cfg.ctx <= 0 or cfg.n_layer <= 0:
            raise ValueError("ctx and n_layer must be positive")
        configure_determinism(cfg.device)

        self.cfg = cfg
        self.ctx = cfg.ctx
        # Instance attribute shadows the class default; byte configs resolve to
        # 256 so nothing about the byte model changes.
        self.vocab_size = resolve_vocab_size(cfg)
        gpt_mlp_width = getattr(cfg, "gpt_mlp_width", 0)
        if not gpt_mlp_width:
            gpt_mlp_width = 4 * cfg.d_model
        self.token_embedding = nn.Embedding(self.vocab_size, cfg.d_model)
        self.position_embedding = nn.Parameter(torch.empty(cfg.ctx, cfg.d_model))
        self.blocks = nn.ModuleList(
            [
                DecoderBlock(cfg.d_model, cfg.n_heads, cfg.ctx, gpt_mlp_width)
                for _ in range(cfg.n_layer)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, self.vocab_size, bias=False)
        self.apply(self._init_weights)
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        # A module-level tied weight makes the invariant directly inspectable
        # while retaining the MPS-specific lookup path below.
        self.lm_head.weight = self.token_embedding.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def _embed(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.device.type in {"cuda", "mps"}:
            onehot = F.one_hot(tokens, self.vocab_size).to(self.token_embedding.weight.dtype)
            return onehot @ self.token_embedding.weight
        return self.token_embedding(tokens)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2:
            raise ValueError(f"tokens must have shape (batch, time), got {tokens.shape}")
        if tokens.shape[1] > self.ctx:
            raise ValueError(f"sequence length {tokens.shape[1]} exceeds ctx={self.ctx}")
        time = tokens.shape[1]
        hidden = self._embed(tokens) + self.position_embedding[:time]
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.final_norm(hidden)
        return self.lm_head(hidden)


def parameter_count(model: nn.Module) -> int:
    """Count unique trainable parameter objects (tied weights count once)."""
    return sum(parameter.numel() for parameter in model.parameters())


@dataclass(frozen=True)
class TokenLMConfig(LMConfig):
    """Token-vocabulary GPT config."""

    vocab_kind: str = "bpe"
    vocab_size: int = 8192


# ~10.4M parameters with tied embeddings
TOKENGPT_DESIGN = {
    "task": "lm",
    "arch": "gpt",
    "n_layer": 4,
    "d_model": 384,
    "n_heads": 6,
    "d_mlp": 1536,
    "gpt_mlp_width": 1536,
    "ctx": 512,
    "vocab_kind": "bpe",
    "vocab_size": 8192,
    "lr": 3e-4,
    "betas": (0.9, 0.95),
    "weight_decay": 0.1,
    "batch_size": 64,
    "icl_early_window": (40, 60),
    "icl_late_window": (480, 512),
    "icl_thresh": 0.10,
    "eval_every": 100,
    "persist_evals": 5,
}


def token_gpt_config(**overrides) -> "TokenLMConfig":
    """TokenGPT config with optional field overrides."""
    fields = dict(TOKENGPT_DESIGN)
    fields.update(overrides)
    return TokenLMConfig(**fields)
