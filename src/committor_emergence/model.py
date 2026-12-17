"""Models for modular addition, sparse parity and S5 composition."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OneLayerTransformer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.d_model
        if cfg.task == "modadd":
            vocab_size, seq_len, n_classes = cfg.p + 1, 3, cfg.p
        elif cfg.task == "permcomp":
            # I/O-identical to modadd: [a, b, =] -> class; p = group order (m!)
            vocab_size, seq_len, n_classes = cfg.p + 1, 3, cfg.p
        elif cfg.task == "parity3":
            vocab_size, seq_len, n_classes = 2, cfg.n_bits, 2
        else:
            raise ValueError(
                f"unknown task {cfg.task!r}; expected 'modadd', 'permcomp' or 'parity3'"
            )
        self.cfg = cfg
        self.embed = nn.Embedding(vocab_size, d)
        self.pos = nn.Parameter(torch.randn(seq_len, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, cfg.n_heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, cfg.d_mlp), nn.ReLU(), nn.Linear(cfg.d_mlp, d))
        self.ln1 = nn.LayerNorm(d) if cfg.use_layernorm else nn.Identity()
        self.ln2 = nn.LayerNorm(d) if cfg.use_layernorm else nn.Identity()
        self.unembed = nn.Linear(d, n_classes, bias=False)
        self.register_buffer(
            "mask", torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
        )

    def forward(self, x):
        # one-hot matmul instead of embed(x): deterministic backward on MPS/CUDA
        onehot = F.one_hot(x, self.embed.num_embeddings).to(self.embed.weight.dtype)
        h = onehot @ self.embed.weight + self.pos
        a, _ = self.attn(
            self.ln1(h), self.ln1(h), self.ln1(h), attn_mask=self.mask, need_weights=False
        )
        h = h + a
        h = h + self.mlp(self.ln2(h))
        return self.unembed(h[:, -1, :])  # logits at final sequence position


class TwoLayerMLP(nn.Module):
    """Two affine layers over concatenated per-position one-hot inputs."""

    def __init__(self, cfg):
        super().__init__()
        if cfg.task == "modadd":
            vocab_size, seq_len, n_classes = cfg.p + 1, 3, cfg.p
        elif cfg.task == "permcomp":
            # I/O-identical to modadd: [a, b, =] -> class; p = group order (m!)
            vocab_size, seq_len, n_classes = cfg.p + 1, 3, cfg.p
        elif cfg.task == "parity3":
            vocab_size, seq_len, n_classes = 2, cfg.n_bits, 2
        else:
            raise ValueError(
                f"unknown task {cfg.task!r}; expected 'modadd', 'permcomp' or 'parity3'"
            )
        self.cfg = cfg
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.fc1 = nn.Linear(seq_len * vocab_size, cfg.d_mlp)
        self.fc2 = nn.Linear(cfg.d_mlp, n_classes)

    def forward(self, x):
        onehot = F.one_hot(x, self.vocab_size).to(self.fc1.weight.dtype)
        h = onehot.flatten(start_dim=1)
        return self.fc2(F.relu(self.fc1(h)))


def build_model(cfg):
    """Construct the configured architecture without changing defaults."""
    arch = getattr(cfg, "arch", "transformer")
    if arch == "transformer":
        return OneLayerTransformer(cfg)
    if arch == "mlp2":
        return TwoLayerMLP(cfg)
    if arch == "gpt" and cfg.task == "lm":
        from .model_gpt import ByteGPT

        return ByteGPT(cfg)
    raise ValueError(
        f"unknown architecture {arch!r}; expected 'transformer', 'mlp2', "
        "or task='lm' with arch='gpt'"
    )


@torch.no_grad()
def accuracy(model, x, y, batch=4096):
    model.eval()
    correct = 0
    for i in range(0, len(x), batch):
        logits = model(x[i : i + batch])
        correct += (logits.argmax(-1) == y[i : i + batch]).sum().item()
    model.train()
    return correct / len(x)


@torch.no_grad()
def ensemble_accuracy(model_a, model_b, x, y, batch=4096):
    """Output-logit ensemble control: average logits, then argmax."""
    model_a.eval()
    model_b.eval()
    correct = 0
    for i in range(0, len(x), batch):
        logits = model_a(x[i : i + batch]) + model_b(x[i : i + batch])
        correct += (logits.argmax(-1) == y[i : i + batch]).sum().item()
    model_a.train()
    model_b.train()
    return correct / len(x)
