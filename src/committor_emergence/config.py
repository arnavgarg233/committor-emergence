"""Fixed experiment configuration."""

import hashlib
import json
from dataclasses import asdict, dataclass, replace


@dataclass(frozen=True)
class Config:
    # --- task ---
    task: str = "modadd"  # "modadd" | "parity3" | "lm"
    p: int = 113  # modular addition mod p
    train_frac: float = 0.30  # fixed 30% train split
    split_seed: int = 1000  # fixed across ALL runs (shared split)
    n_bits: int = 30  # parity3 input width
    k: int = 3  # parity3 secret-coordinate count
    dataset_size: int = 10_000  # parity3 sampled binary vectors

    # --- model ---
    arch: str = "transformer"  # "transformer" | "mlp2" | "gpt"
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 512
    use_layernorm: bool = False

    # --- optimization ---
    lr: float = 1e-3
    weight_decay: float = 1.0  # 1e-2 gave no grokking within 200k steps
    betas: tuple = (0.9, 0.98)
    batch_size: int = 256

    # --- evaluation / event definition ---
    eval_every: int = 100  # optimizer updates between evals
    ckpt_every: int = 500
    train_acc_thresh: float = 0.99
    test_acc_thresh: float = 0.95
    persist_evals: int = 5  # must hold 5 consecutive evals

    # --- parent eligibility ---
    memo_test_band: float = 0.10  # parent test acc must be <= chance + band
    parent_q_max: float = 0.25
    parent_branches: int = 64  # 16 branches cannot certify q <= 0.25 (Jeffreys)

    # --- horizons ---
    horizon: int = 10_000  # median memorization-to-grokking gap (5k), clamped to [10k, 100k]
    max_train_steps: int = 200_000  # calibration runs stop here regardless

    # --- device ---
    device: str = "cpu"  # "cpu" | "mps" | "cuda"

    def hash(self) -> str:
        d = asdict(self)
        # keep hashes of existing transformer runs unchanged
        if d["arch"] == "transformer":
            del d["arch"]
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, default=str)


DEFAULT = Config()


@dataclass(frozen=True)
class LMConfig(Config):
    """Byte-level language-model configuration."""

    task: str = "lm"
    arch: str = "gpt"
    n_layer: int = 4
    ctx: int = 256
    vocab_kind: str = "byte"
    corpus_path: str = None
    # Zero retains the local four-times-width GPT default.  Cloud configs
    # pass d_mlp=512 explicitly, which is mapped to this field below.
    gpt_mlp_width: int = 0
    unique_tokens: int = 4_096
    total_tokens: int = 2_000_000
    batch_size: int = 8
    icl_early_window: tuple = (40, 60)
    icl_late_window: tuple = (224, 256)
    icl_thresh: float = 0.10


_LM_FIELDS = {
    "n_layer",
    "ctx",
    "vocab_kind",
    "unique_tokens",
    "total_tokens",
    "icl_early_window",
    "icl_late_window",
    "icl_thresh",
    "corpus_path",
    "gpt_mlp_width",
}


def with_overrides(**kw) -> Config:
    wants_lm = (
        kw.get("task") == "lm" or kw.get("arch") == "gpt" or bool(_LM_FIELDS.intersection(kw))
    )
    if not wants_lm:
        return replace(DEFAULT, **kw)

    if kw.get("task", "lm") != "lm":
        raise ValueError("LM-only config fields require task='lm'")
    if kw.get("arch", "gpt") != "gpt":
        raise ValueError("task='lm' requires arch='gpt'")
    if "d_mlp" in kw and "gpt_mlp_width" not in kw:
        kw["gpt_mlp_width"] = kw["d_mlp"]
    return replace(LMConfig(), **kw)
