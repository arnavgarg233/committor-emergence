"""Small deterministic Transformer for paired symbolic ICL episodes."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ICLTransformer(nn.Module):
    """One causal attention block over `(key, value)` positions."""

    def __init__(self, cfg):
        super().__init__()
        cfg.validate()
        d_model = cfg.d_model
        sequence_length = cfg.n_examples + 1
        self.cfg = cfg
        self.key_embed = nn.Embedding(cfg.n_keys, d_model)
        self.value_embed = nn.Embedding(cfg.n_values + 1, d_model)
        self.pos = nn.Parameter(torch.randn(sequence_length, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, cfg.n_heads, batch_first=True, dropout=0.0)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, cfg.d_mlp),
            nn.ReLU(),
            nn.Linear(cfg.d_mlp, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model) if cfg.use_layernorm else nn.Identity()
        self.ln2 = nn.LayerNorm(d_model) if cfg.use_layernorm else nn.Identity()
        self.unembed = nn.Linear(d_model, cfg.n_values, bias=False)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool), diagonal=1),
        )

    def forward(self, x):
        key_onehot = F.one_hot(x[..., 0], self.key_embed.num_embeddings).to(
            self.key_embed.weight.dtype
        )
        value_onehot = F.one_hot(x[..., 1], self.value_embed.num_embeddings).to(
            self.value_embed.weight.dtype
        )
        hidden = key_onehot @ self.key_embed.weight
        hidden = hidden + value_onehot @ self.value_embed.weight + self.pos
        normalized = self.ln1(hidden)
        attended, _ = self.attn(
            normalized, normalized, normalized, attn_mask=self.mask, need_weights=False
        )
        hidden = hidden + attended
        hidden = hidden + self.mlp(self.ln2(hidden))
        return self.unembed(hidden[:, -1, :])


class ReddyICLTransformer(nn.Module):
    """Reddy/Chan variant: LINEAR PROJECTION of continuous item vectors."""

    def __init__(self, cfg):
        super().__init__()
        cfg.validate()
        d_model = cfg.d_model
        sequence_length = cfg.n_examples + 1
        self.cfg = cfg
        self.item_dim = cfg.item_dim
        self.n_labels = cfg.n_labels
        self.item_proj = nn.Linear(cfg.item_dim, d_model)
        self.label_embed = nn.Embedding(cfg.n_labels + 1, d_model)
        self.pos = nn.Parameter(torch.randn(sequence_length, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, cfg.n_heads, batch_first=True, dropout=0.0)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, cfg.d_mlp),
            nn.ReLU(),
            nn.Linear(cfg.d_mlp, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model) if cfg.use_layernorm else nn.Identity()
        self.ln2 = nn.LayerNorm(d_model) if cfg.use_layernorm else nn.Identity()
        self.unembed = nn.Linear(d_model, cfg.n_labels, bias=False)
        self.register_buffer(
            "mask",
            torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool), diagonal=1),
        )

    def forward(self, x):
        items = x[..., : self.item_dim]
        labels = x[..., self.item_dim].to(torch.long)
        label_onehot = F.one_hot(labels, self.label_embed.num_embeddings).to(
            self.label_embed.weight.dtype
        )
        hidden = self.item_proj(items)
        hidden = hidden + label_onehot @ self.label_embed.weight + self.pos
        normalized = self.ln1(hidden)
        attended, _ = self.attn(
            normalized, normalized, normalized, attn_mask=self.mask, need_weights=False
        )
        hidden = hidden + attended
        hidden = hidden + self.mlp(self.ln2(hidden))
        return self.unembed(hidden[:, -1, :])


@torch.no_grad()
def query_accuracy(model, x, y, batch_size=2048):
    """Deterministic query-position accuracy, preserving train/eval mode."""
    was_training = model.training
    model.eval()
    correct = 0
    for start in range(0, len(x), batch_size):
        logits = model(x[start : start + batch_size])
        correct += int((logits.argmax(dim=-1) == y[start : start + batch_size]).sum().item())
    model.train(was_training)
    return correct / len(x)


def evaluate_icl(model, data, cfg):
    """Return held-out contextual and familiar no-support accuracies."""
    return {
        "icl_score": query_accuracy(model, data.icl_x, data.icl_y, cfg.eval_batch_size),
        "memorization_score": query_accuracy(model, data.memo_x, data.memo_y, cfg.eval_batch_size),
    }
