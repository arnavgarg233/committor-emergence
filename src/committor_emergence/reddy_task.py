"""In-context classification task following Reddy and Chan et al."""

import hashlib
import json
from dataclasses import asdict, dataclass, replace

import torch

from .icl_task import ICLData


@dataclass(frozen=True)
class ReddyConfig:
    """Reddy/Chan continuous-item ICL classification configuration."""

    task: str = "reddy"

    # Latent Gaussian-cluster structure and episode construction.
    n_classes: int = 64  # K -- data diversity (the swept knob)
    n_eval_classes: int = 32  # held-out classes for the few-shot ICL probe
    item_dim: int = 16  # D -- continuous item-vector dimension
    within_class_std: float = 0.10  # eta -- within-class Gaussian noise scale
    n_labels: int = 8  # L -- number of discrete labels
    burstiness: int = 3  # copies of the query class in a bursty context
    n_examples: int = 8  # context exemplars (sequence length = n+1)
    episodes_per_class: int = 16
    eval_episodes_per_class: int = 16
    split_seed: int = 1000

    # One-block causal Transformer (matches the symbolic model's shape).
    d_model: int = 64
    n_heads: int = 4
    d_mlp: int = 128
    use_layernorm: bool = True

    # AdamW and batching.
    lr: float = 1e-3
    weight_decay: float = 1e-2
    betas: tuple = (0.9, 0.98)
    batch_size: int = 32
    eval_batch_size: int = 2048

    # Persistent dual-basin measurements (identical semantics to symbolic).
    eval_every: int = 100
    ckpt_every: int = 1000
    persist_evals: int = 5
    icl_acc_thresh: float = 0.90
    memorization_acc_thresh: float = 0.90
    max_train_steps: int = 10_000

    device: str = "cpu"

    def validate(self) -> "ReddyConfig":
        if self.task != "reddy":
            raise ValueError(f"ReddyConfig.task must be 'reddy', got {self.task!r}")
        if self.n_classes < 2:
            raise ValueError("n_classes must be at least 2")
        if self.n_eval_classes < 1:
            raise ValueError("n_eval_classes must be at least 1")
        if self.item_dim < 1:
            raise ValueError("item_dim must be at least 1")
        if self.within_class_std < 0:
            raise ValueError("within_class_std must be nonnegative")
        if self.n_labels < 2:
            raise ValueError("n_labels must be at least 2")
        if not 1 <= self.burstiness <= self.n_examples:
            raise ValueError("burstiness must satisfy 1 <= burstiness <= n_examples")
        if self.n_examples < 1:
            raise ValueError("n_examples must be at least 1")
        integer_positive = {
            "episodes_per_class": self.episodes_per_class,
            "eval_episodes_per_class": self.eval_episodes_per_class,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "d_mlp": self.d_mlp,
            "batch_size": self.batch_size,
            "eval_batch_size": self.eval_batch_size,
            "eval_every": self.eval_every,
            "ckpt_every": self.ckpt_every,
            "persist_evals": self.persist_evals,
            "max_train_steps": self.max_train_steps,
        }
        for name, value in integer_positive.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        training_episodes = self.n_classes * self.episodes_per_class
        if training_episodes <= self.batch_size:
            raise ValueError(
                "each diversity cell must contain at least two minibatches "
                "so sibling sampler seeds change minibatch membership; got "
                f"{training_episodes} episodes and batch_size="
                f"{self.batch_size}"
            )
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be nonnegative")
        if len(self.betas) != 2 or not all(0 <= b < 1 for b in self.betas):
            raise ValueError("betas must contain two values in [0, 1)")
        for name, value in {
            "icl_acc_thresh": self.icl_acc_thresh,
            "memorization_acc_thresh": self.memorization_acc_thresh,
        }.items():
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1], got {value}")
        return self

    def hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


REDDY_DEFAULT = ReddyConfig()


def with_reddy_overrides(**overrides) -> ReddyConfig:
    """Return the default Reddy config with validated explicit overrides."""
    return replace(REDDY_DEFAULT, **overrides).validate()


def _component_seed(cfg, component: str) -> int:
    identity = f"reddy|{component}|split={cfg.split_seed}|D={cfg.item_dim}|L={cfg.n_labels}"
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big") >> 1


def _class_centers(cfg, count: int, component: str) -> torch.Tensor:
    generator = torch.Generator().manual_seed(_component_seed(cfg, component))
    centers = torch.randn(count, cfg.item_dim, generator=generator)
    return centers / centers.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _other_class(query_class: int, pool_size: int, count: int, generator):
    picks = torch.randint(0, pool_size - 1, (count,), generator=generator)
    return picks + (picks >= query_class).to(torch.long)


def _episodes(
    cfg,
    centers,
    in_weights_labels,
    episodes_per_class,
    component,
    *,
    support_query,
    per_episode_labels,
):
    generator = torch.Generator().manual_seed(_component_seed(cfg, component))
    n_classes = centers.shape[0]
    query_marker = float(cfg.n_labels)
    n_context = cfg.n_examples
    n_distract = n_context - (cfg.burstiness if support_query else 0)
    examples = []
    targets = []
    for query_class in range(n_classes):
        for _ in range(episodes_per_class):
            distractors = _other_class(query_class, n_classes, n_distract, generator)
            if support_query:
                context_classes = torch.cat(
                    (torch.full((cfg.burstiness,), query_class, dtype=torch.long), distractors)
                )
            else:
                context_classes = distractors

            if per_episode_labels:
                # Random label per class this episode; only in-context
                # copying can recover the held-out query's label.
                label_pool = torch.randint(0, cfg.n_labels, (n_classes,), generator=generator)
                context_labels = label_pool[context_classes]
                target = int(label_pool[query_class])
            else:
                context_labels = in_weights_labels[context_classes]
                target = int(in_weights_labels[query_class])

            noise = torch.randn(n_context + 1, cfg.item_dim, generator=generator)
            context_items = centers[context_classes] + cfg.within_class_std * noise[:n_context]
            query_item = centers[query_class] + cfg.within_class_std * noise[n_context]

            order = torch.randperm(n_context, generator=generator)
            context_items = context_items[order]
            context_labels = context_labels[order]

            sequence = torch.zeros(n_context + 1, cfg.item_dim + 1)
            sequence[:n_context, : cfg.item_dim] = context_items
            sequence[:n_context, cfg.item_dim] = context_labels.to(torch.float32)
            sequence[n_context, : cfg.item_dim] = query_item
            sequence[n_context, cfg.item_dim] = query_marker
            examples.append(sequence)
            targets.append(target)
    return (torch.stack(examples), torch.tensor(targets, dtype=torch.long))


def build_reddy_data(cfg) -> ICLData:
    """Build the fixed data used by every sibling for this configuration."""
    cfg.validate()
    train_centers = _class_centers(cfg, cfg.n_classes, "train_centers")
    eval_centers = _class_centers(cfg, cfg.n_eval_classes, "eval_centers")
    in_weights_labels = torch.arange(cfg.n_classes, dtype=torch.long) % cfg.n_labels

    train_x, train_y = _episodes(
        cfg,
        train_centers,
        in_weights_labels,
        cfg.episodes_per_class,
        "training_episodes",
        support_query=True,
        per_episode_labels=False,
    )
    icl_x, icl_y = _episodes(
        cfg,
        eval_centers,
        None,
        cfg.eval_episodes_per_class,
        "icl_probe_episodes",
        support_query=True,
        per_episode_labels=True,
    )
    memo_x, memo_y = _episodes(
        cfg,
        train_centers,
        in_weights_labels,
        cfg.eval_episodes_per_class,
        "memorization_probe_episodes",
        support_query=False,
        per_episode_labels=False,
    )
    return ICLData(train_x, train_y, icl_x, icl_y, memo_x, memo_y)
