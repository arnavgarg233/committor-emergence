"""Configuration for the symbolic in-context learning task."""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class ICLConfig:
    """Small item--label ICL experiment configuration."""

    task: str = "icl"

    # Latent balanced random functions and episode construction.
    n_keys: int = 32
    n_values: int = 2
    n_examples: int = 8
    n_train_mappings: int = 64
    episodes_per_mapping: int = 64
    n_eval_mappings: int = 64
    eval_episodes_per_mapping: int = 16
    split_seed: int = 1000

    # One-block causal Transformer.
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

    # Persistent dual-basin measurements.
    eval_every: int = 100
    ckpt_every: int = 1000
    persist_evals: int = 5
    icl_acc_thresh: float = 0.90
    memorization_acc_thresh: float = 0.90
    max_train_steps: int = 10_000

    device: str = "cpu"

    def validate(self) -> "ICLConfig":
        if self.task != "icl":
            raise ValueError(f"ICLConfig.task must be 'icl', got {self.task!r}")
        if self.n_keys < 2:
            raise ValueError("n_keys must be at least 2")
        if not 2 <= self.n_values <= self.n_keys:
            raise ValueError("n_values must satisfy 2 <= n_values <= n_keys")
        if self.n_keys % self.n_values:
            raise ValueError("n_keys must be divisible by n_values for balanced mappings")
        if not 1 <= self.n_examples < self.n_keys:
            raise ValueError(
                "n_examples must satisfy 1 <= n_examples < n_keys so the "
                "no-support memorization probe can exclude the query"
            )
        integer_positive = {
            "n_train_mappings": self.n_train_mappings,
            "episodes_per_mapping": self.episodes_per_mapping,
            "n_eval_mappings": self.n_eval_mappings,
            "eval_episodes_per_mapping": self.eval_episodes_per_mapping,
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
        training_episodes = self.n_train_mappings * self.episodes_per_mapping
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
        if len(self.betas) != 2 or not all(0 <= beta < 1 for beta in self.betas):
            raise ValueError("betas must contain two values in [0, 1)")
        for name, value in {
            "icl_acc_thresh": self.icl_acc_thresh,
            "memorization_acc_thresh": self.memorization_acc_thresh,
        }.items():
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must lie in [0, 1], got {value}")

        count_per_value = self.n_keys // self.n_values
        available = math.factorial(self.n_keys)
        available //= math.factorial(count_per_value) ** self.n_values
        requested = self.n_train_mappings + self.n_eval_mappings
        if requested > available:
            raise ValueError(
                f"requested {requested} unique balanced mappings but only {available} exist"
            )
        return self

    def hash(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


ICL_DEFAULT = ICLConfig()


def with_icl_overrides(**overrides) -> ICLConfig:
    """Return the default ICL config with validated explicit overrides."""
    return replace(ICL_DEFAULT, **overrides).validate()
