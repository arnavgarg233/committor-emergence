#!/usr/bin/env python3
"""Core protocol for the Pythia 14M continuation waves.

Full runs need released Pythia 14M checkpoints, a slice of the training data, the
`transformers` package and a CUDA GPU; the tiny model and synthetic stream run on CPU.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import platform
import random
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import beta

PARENT_STEP = 1_000
ENDPOINT_STEP = 1_750
BRANCH_UPDATES = ENDPOINT_STEP - PARENT_STEP
THRESHOLD_NATS = -2.5
SEQUENCE_LENGTH = 2_048
GLOBAL_BATCH_SEQUENCES = 512
MICRO_BATCH_SEQUENCES = 32
VOCAB_SIZE = 50_304
PROBE_N_SEQUENCES = 64
PROBE_HALF_LENGTH = 48
PROBE_SEED = 1_729
TRAIN_RNG_SEED = 1_729
DATA_SOURCE_SEED = 7
PEAK_LR = 1.0e-3
MIN_LR = 1.0e-4
WARMUP_STEPS = 1_430
TRAIN_STEPS = 143_000
BETA1 = 0.9
BETA2 = 0.95
ADAM_EPS = 1.0e-8
WEIGHT_DECAY = 0.1
CLIP_GRAD = 1.0
INITIAL_LOSS_SCALE = 4_096.0
SLICE_BYTES = 12 * 2**30
ATTENTION_IMPLEMENTATION = "sdpa"
LOSS_IGNORE_INDEX = -100

WAVE_PARENT_LAYOUT = {
    1: (1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4),
    2: (1, 1, 2, 2, 3, 3, 4, 4),
}

DEFAULT_WAVE_SEEDS = {
    1: tuple(range(20_270_001, 20_270_016)),
    2: tuple(range(20_271_001, 20_271_009)),
}

PAPER_WAVE1_CLUSTERS = {
    1: (-4.3136, -4.1759),
    2: (-3.8330, -3.7048),
    3: (-5.5062, -5.3262),
    4: (-1.2766, -1.2261),
}

PAPER_WAVE1_COUNTS = {
    1: (4, 4),
    2: (4, 4),
    3: (4, 4),
    4: (0, 3),
}


@dataclass(frozen=True)
class EffectiveConfig:
    parent_step: int = PARENT_STEP
    endpoint_step: int = ENDPOINT_STEP
    branch_updates: int = BRANCH_UPDATES
    threshold_nats: float = THRESHOLD_NATS
    sequence_length: int = SEQUENCE_LENGTH
    global_batch_sequences: int = GLOBAL_BATCH_SEQUENCES
    micro_batch_sequences: int = MICRO_BATCH_SEQUENCES
    vocab_size: int = VOCAB_SIZE
    probe_n_sequences: int = PROBE_N_SEQUENCES
    probe_half_length: int = PROBE_HALF_LENGTH
    probe_seed: int = PROBE_SEED
    training_rng_seed: int = TRAIN_RNG_SEED
    peak_lr: float = PEAK_LR
    min_lr: float = MIN_LR
    warmup_steps: int = WARMUP_STEPS
    train_steps: int = TRAIN_STEPS
    beta1: float = BETA1
    beta2: float = BETA2
    adam_eps: float = ADAM_EPS
    weight_decay: float = WEIGHT_DECAY
    clip_grad: float = CLIP_GRAD
    initial_loss_scale: float = INITIAL_LOSS_SCALE
    working_dtype: str = "float16"
    master_dtype: str = "float32"
    attention_implementation: str = ATTENTION_IMPLEMENTATION
    data_dtype: str = "little-endian uint16"
    data_slice_bytes: int = SLICE_BYTES
    data_record_rule: str = "contiguous 2048-token records; seeded permutation; no replacement"
    score_rule: str = "mean induction NLL minus mean first-copy NLL"
    threshold_rule: str = "score <= -2.5 nats at global step 1750"
    optimizer_rule: str = "new AdamW moments and new Adam step counter per branch"
    clock_rule: str = "learning-rate schedule and global iteration continue from step 1000"


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256_file(path: Path, chunk_bytes: int = 8 * 2**20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_bytes)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def configure_determinism(device: torch.device, seed: int = TRAIN_RNG_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    # Debug aid only: it NaN-fills allocations that are always fully written
    # before they are read. Leaving it on costs about 3 percent of wall time and
    # changes no computed value.
    torch.utils.deterministic.fill_uninitialized_memory = False


def learning_rate(global_step: int, cfg: EffectiveConfig) -> float:
    if global_step <= cfg.warmup_steps:
        return cfg.peak_lr * global_step / cfg.warmup_steps
    progress = min(
        1.0,
        (global_step - cfg.warmup_steps) / (cfg.train_steps - cfg.warmup_steps),
    )
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return cfg.min_lr + (cfg.peak_lr - cfg.min_lr) * cosine


def jeffreys_interval(events: int, total: int) -> tuple[float, float]:
    if total <= 0 or not 0 <= events <= total:
        raise ValueError("invalid binomial counts")
    low = 0.0 if events == 0 else float(beta.ppf(0.025, events + 0.5, total - events + 0.5))
    high = 1.0 if events == total else float(beta.ppf(0.975, events + 0.5, total - events + 0.5))
    return low, high


def exact_homogeneity_test(
    row_totals: Sequence[int], row_events: Sequence[int]
) -> dict[str, object]:
    """Two-sided Fisher-Freeman-Halton test for a parent by binary table.

    The row totals and event margin are fixed. Tables with conditional
    probability no larger than the observed table are included.
    """
    if len(row_totals) != len(row_events) or not row_totals:
        raise ValueError("row totals and events must have equal nonzero length")
    if any(n < 0 or k < 0 or k > n for n, k in zip(row_totals, row_events)):
        raise ValueError("invalid table")
    event_total = sum(row_events)
    grand_total = sum(row_totals)
    denominator = math.comb(grand_total, event_total)
    observed_numerator = math.prod(math.comb(n, k) for n, k in zip(row_totals, row_events))
    included_numerator = 0
    enumerated = 0
    for candidate in itertools.product(*(range(n + 1) for n in row_totals)):
        if sum(candidate) != event_total:
            continue
        enumerated += 1
        numerator = math.prod(math.comb(n, k) for n, k in zip(row_totals, candidate))
        if numerator <= observed_numerator:
            included_numerator += numerator
    divisor = math.gcd(included_numerator, denominator)
    return {
        "method": "two-sided Fisher-Freeman-Halton conditional exact test",
        "two_sided_rule": "sum tables with probability <= observed probability",
        "row_totals": list(row_totals),
        "row_events": list(row_events),
        "event_total": event_total,
        "nonevent_total": grand_total - event_total,
        "observed_probability": observed_numerator / denominator,
        "p_value": included_numerator / denominator,
        "exact_fraction": f"{included_numerator // divisor}/{denominator // divisor}",
        "enumerated_tables": enumerated,
    }


def parse_branch_specs(wave: int, values: Sequence[str] | None) -> list[tuple[int, int]]:
    layout = WAVE_PARENT_LAYOUT[wave]
    if not values:
        return list(zip(layout, DEFAULT_WAVE_SEEDS[wave]))
    if any(":" in value for value in values):
        if not all(":" in value for value in values):
            raise ValueError("use either all integer seeds or all PARENT:SEED entries")
        specs = []
        for value in values:
            parent_text, seed_text = value.split(":", 1)
            parent, seed = int(parent_text), int(seed_text)
            if parent not in (1, 2, 3, 4):
                raise ValueError(f"invalid parent {parent}")
            specs.append((parent, seed))
    else:
        seeds = [int(value) for value in values]
        if len(seeds) != len(layout):
            raise ValueError(
                f"wave {wave} needs {len(layout)} integer seeds, or use PARENT:SEED for a shard"
            )
        specs = list(zip(layout, seeds))
    if len({seed for _, seed in specs}) != len(specs):
        raise ValueError("data-order seeds must be unique within a launch")
    other_wave = 1 if wave == 2 else 2
    overlap = {seed for _, seed in specs} & set(DEFAULT_WAVE_SEEDS[other_wave])
    if overlap:
        raise ValueError(
            f"seeds overlap the frozen defaults for wave {other_wave}: {sorted(overlap)}"
        )
    return specs


class TokenRecordStream:
    """A branch-specific, without-replacement record order over one shared slice."""

    def __init__(
        self,
        path: Path,
        sequence_length: int,
        required_records: int,
        seed: int,
    ) -> None:
        if path.stat().st_size != SLICE_BYTES:
            raise ValueError(
                f"data file must be exactly {SLICE_BYTES} bytes, got {path.stat().st_size}"
            )
        self.array = np.memmap(path, mode="r", dtype="<u2")
        if self.array.size % sequence_length:
            raise ValueError("data slice is not an integer number of records")
        self.records = self.array.reshape(-1, sequence_length)
        if required_records > len(self.records):
            raise ValueError(f"need {required_records} records but slice has {len(self.records)}")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.order = torch.randperm(len(self.records), generator=generator)[
            :required_records
        ].numpy()
        self.position = 0

    @property
    def order_sha256(self) -> str:
        return hashlib.sha256(self.order.astype("<i8", copy=False).tobytes()).hexdigest()

    def next(self, count: int) -> torch.Tensor:
        end = self.position + count
        if end > len(self.order):
            raise RuntimeError("single-pass record stream exhausted")
        indices = self.order[self.position : end]
        self.position = end
        values = np.asarray(self.records[indices], dtype=np.int64)
        return torch.from_numpy(values)


class SyntheticRecordStream:
    """CPU smoke-test stream with the same ordering interface."""

    def __init__(
        self,
        sequence_length: int,
        required_records: int,
        seed: int,
        vocab_size: int,
    ) -> None:
        source = np.random.default_rng(DATA_SOURCE_SEED)
        record_count = max(required_records * 3, 64)
        self.records = source.integers(
            0, vocab_size, size=(record_count, sequence_length), dtype=np.int64
        )
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.order = torch.randperm(record_count, generator=generator)[:required_records].numpy()
        self.position = 0

    @property
    def order_sha256(self) -> str:
        return hashlib.sha256(self.order.astype("<i8", copy=False).tobytes()).hexdigest()

    def next(self, count: int) -> torch.Tensor:
        end = self.position + count
        if end > len(self.order):
            raise RuntimeError("single-pass record stream exhausted")
        indices = self.order[self.position : end]
        self.position = end
        return torch.from_numpy(self.records[indices].copy())


class TinyCausalLM(torch.nn.Module):
    """Small causal model used only when explicitly requested for smoke testing."""

    def __init__(self, vocab_size: int, hidden_size: int = 32) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(vocab_size, hidden_size)
        self.rnn = torch.nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.output = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        self.config = SimpleNamespace(vocab_size=vocab_size)

    def forward(self, input_ids, use_cache=False):
        del use_cache
        hidden, _ = self.rnn(self.embed(input_ids))
        return SimpleNamespace(logits=self.output(hidden))


def load_tiny_parent(parent_seed: int, vocab_size: int) -> torch.nn.Module:
    torch.manual_seed(90_000 + parent_seed)
    return TinyCausalLM(vocab_size=vocab_size)


def load_parent_model(parent_dir: Path) -> torch.nn.Module:
    """Load one downloaded Hugging Face GPT-NeoX parent checkpoint.

    Both the full run path and the smoke path use this loader, so a smoke run
    exercises the same weight mapping as a paper run. The released GPT-NeoX
    checkpoints store the output head as embed_out; transformers applies that
    rename to lm_head inside from_pretrained, so the checkpoint must not be fed
    to load_state_dict against a hand-built module.
    """
    from transformers import AutoModelForCausalLM

    if not (parent_dir / "config.json").is_file():
        raise FileNotFoundError(f"missing {parent_dir / 'config.json'}")
    if not any(
        (parent_dir / name).is_file() for name in ("pytorch_model.bin", "model.safetensors")
    ):
        raise FileNotFoundError(f"no recognized weights file in {parent_dir}")
    return AutoModelForCausalLM.from_pretrained(
        str(parent_dir),
        local_files_only=True,
        torch_dtype=torch.float32,
        attn_implementation=ATTENTION_IMPLEMENTATION,
    )


def build_probe(vocab_size: int, n_sequences: int, half_length: int, seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    rows = []
    for _ in range(n_sequences):
        values = torch.randperm(vocab_size, generator=generator)[:half_length]
        rows.append(torch.cat((values, values)))
    return torch.stack(rows)


@torch.no_grad()
def induction_score(
    model: torch.nn.Module,
    probe: torch.Tensor,
    half_length: int,
    device: torch.device,
    chunk_size: int = 8,
) -> dict[str, float | int]:
    """Return induction NLL minus first-copy NLL on a fixed repeated-token bank."""
    was_training = model.training
    model.eval()
    base_sum = 0.0
    induction_sum = 0.0
    base_hits = 0
    induction_hits = 0
    count = 0
    base_positions = torch.arange(half_length - 1, device=device)
    induction_positions = base_positions + half_length
    for start in range(0, len(probe), chunk_size):
        tokens = probe[start : start + chunk_size].to(device, non_blocking=True)
        logits = model(input_ids=tokens, use_cache=False).logits
        targets = tokens[:, 1:half_length]
        base_logits = logits[:, base_positions, :].float()
        induction_logits = logits[:, induction_positions, :].float()
        flat_targets = targets.reshape(-1)
        base_sum += float(
            F.cross_entropy(
                base_logits.reshape(-1, base_logits.shape[-1]), flat_targets, reduction="sum"
            )
        )
        induction_sum += float(
            F.cross_entropy(
                induction_logits.reshape(-1, induction_logits.shape[-1]),
                flat_targets,
                reduction="sum",
            )
        )
        base_hits += int((base_logits.argmax(-1) == targets).sum())
        induction_hits += int((induction_logits.argmax(-1) == targets).sum())
        count += flat_targets.numel()
    if was_training:
        model.train()
    base_nll = base_sum / count
    induction_nll = induction_sum / count
    return {
        "score_nats": induction_nll - base_nll,
        "induction_nll": induction_nll,
        "baseline_nll": base_nll,
        "induction_accuracy": induction_hits / count,
        "baseline_accuracy": base_hits / count,
        "positions": count,
    }


def _token_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Mean next-token cross entropy in fp32 over every predicted position.

    The final position of each sequence has no next token, so its target is
    LOSS_IGNORE_INDEX. Cross entropy then skips it and divides by the number of
    scored positions, which is the same loss and the same gradient as slicing
    the logits, but without the padded copy that a slice needs in backward.
    """
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        targets,
        ignore_index=LOSS_IGNORE_INDEX,
    )


_COMPILED_TOKEN_LOSS = None


def token_loss_function(device: torch.device):
    """Return the loss function, compiled on CUDA so the logits stay fused.

    Eager cross entropy writes the fp32 logits, the fp32 log-softmax and the
    fp32 gradient as separate 50,304-wide tensors. Inductor fuses the upcast and
    the reduction into one pass and recomputes the softmax in backward, which is
    the same arithmetic on far less memory traffic.
    """
    global _COMPILED_TOKEN_LOSS
    if device.type != "cuda":
        return _token_loss
    if _COMPILED_TOKEN_LOSS is None:
        try:
            _COMPILED_TOKEN_LOSS = torch.compile(_token_loss, dynamic=False)
        except Exception:
            print("WARNING torch.compile unavailable; using eager loss", file=sys.stderr)
            _COMPILED_TOKEN_LOSS = _token_loss
    return _COMPILED_TOKEN_LOSS


def shifted_targets(tokens: torch.Tensor) -> torch.Tensor:
    padding = tokens.new_full((tokens.shape[0], 1), LOSS_IGNORE_INDEX)
    return torch.cat((tokens[:, 1:], padding), dim=1).reshape(-1)


def _master_parameter_groups(model: torch.nn.Module):
    pairs = []
    decay = []
    no_decay = []
    for name, parameter in model.named_parameters():
        master = torch.nn.Parameter(parameter.detach().float().clone(), requires_grad=False)
        pairs.append((name, parameter, master))
        if parameter.ndim <= 1 or name.endswith(".bias") or "layernorm" in name.lower():
            no_decay.append(master)
        else:
            decay.append(master)
    return pairs, decay, no_decay


def _copy_master_to_working(pairs, dtype: torch.dtype) -> None:
    with torch.no_grad():
        for _, working, master in pairs:
            working.copy_(master.to(dtype=dtype))


def _state_digest(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        value = tensor.detach().cpu().contiguous()
        digest.update(str(value.dtype).encode())
        digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


def train_branch(
    model: torch.nn.Module,
    stream,
    cfg: EffectiveConfig,
    device: torch.device,
    score_steps: Iterable[int],
) -> tuple[list[dict[str, object]], dict[str, object]]:
    configure_determinism(device, cfg.training_rng_seed)
    use_fp16 = device.type == "cuda" and cfg.working_dtype == "float16"
    working_dtype = torch.float16 if use_fp16 else torch.float32
    model.to(device=device, dtype=torch.float32)
    pairs, decay, no_decay = _master_parameter_groups(model)
    model.to(dtype=working_dtype)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate(cfg.parent_step, cfg),
        betas=(cfg.beta1, cfg.beta2),
        eps=cfg.adam_eps,
    )
    if optimizer.state:
        raise AssertionError("Adam state was not empty at reset")
    loss_scale = cfg.initial_loss_scale if use_fp16 else 1.0
    accumulation = cfg.global_batch_sequences // cfg.micro_batch_sequences
    if cfg.global_batch_sequences % cfg.micro_batch_sequences:
        raise ValueError("global batch must be divisible by micro batch")
    probe = build_probe(
        cfg.vocab_size, cfg.probe_n_sequences, cfg.probe_half_length, cfg.probe_seed
    )
    wanted_scores = set(score_steps)
    loss_function = token_loss_function(device)
    trajectory = []
    initial = induction_score(model, probe, cfg.probe_half_length, device)
    trajectory.append({"global_step": cfg.parent_step, **initial, "training_loss": None})
    started = time.perf_counter()
    model.train()
    for branch_step in range(1, cfg.branch_updates + 1):
        global_step = cfg.parent_step + branch_step
        for master in decay + no_decay:
            master.grad = None
        # Accumulated on the device in fp64 so that reading the training loss
        # costs one host synchronization per update instead of one per micro
        # batch. Same addends, same order, same precision as the host sum.
        loss_total = torch.zeros((), device=device, dtype=torch.float64)
        for _ in range(accumulation):
            tokens = stream.next(cfg.micro_batch_sequences).to(device, non_blocking=True)
            model.zero_grad(set_to_none=True)
            logits = model(input_ids=tokens, use_cache=False).logits
            loss = loss_function(logits, shifted_targets(tokens))
            loss_total += loss.detach().double()
            (loss * (loss_scale / accumulation)).backward()
            for _, working, master in pairs:
                if working.grad is None:
                    continue
                gradient = working.grad.detach().float() / loss_scale
                if master.grad is None:
                    master.grad = gradient
                else:
                    master.grad.add_(gradient)
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(decay + no_decay, cfg.clip_grad))
        # One check per update instead of one per parameter per micro batch. A
        # nonfinite micro-batch gradient always leaves the accumulated gradient
        # nonfinite, so the total norm is nonfinite too, and the raise still
        # happens before optimizer.step writes anything.
        if not math.isfinite(gradient_norm):
            raise FloatingPointError(
                f"nonfinite gradient at global step {global_step}; no update was written"
            )
        lr = learning_rate(global_step, cfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        _copy_master_to_working(pairs, working_dtype)
        if global_step in wanted_scores or branch_step == cfg.branch_updates:
            scored = induction_score(model, probe, cfg.probe_half_length, device)
            trajectory.append(
                {
                    "global_step": global_step,
                    **scored,
                    "training_loss": float(loss_total) / accumulation,
                    "learning_rate": lr,
                    "gradient_norm_before_clip": gradient_norm,
                }
            )
            model.train()
    elapsed = time.perf_counter() - started
    optimizer_steps = []
    for state in optimizer.state.values():
        step = state.get("step")
        optimizer_steps.append(int(step.item() if torch.is_tensor(step) else step))
    verification = {
        "adam_state_empty_before_first_update": True,
        "optimizer_step_values_at_end": sorted(set(optimizer_steps)),
        "records_consumed": stream.position,
        "tokens_consumed": stream.position * cfg.sequence_length,
        "data_order_sha256": stream.order_sha256,
        "elapsed_seconds": elapsed,
        "final_working_state_sha256": _state_digest(model),
        "working_dtype_effective": str(working_dtype).replace("torch.", ""),
        "loss_scale": loss_scale,
    }
    return trajectory, verification


def cluster_assessment(parent_seed: int, score: float) -> dict[str, object]:
    low, high = PAPER_WAVE1_CLUSTERS[parent_seed]
    if score < low:
        distance = low - score
    elif score > high:
        distance = score - high
    else:
        distance = 0.0
    return {
        "paper_wave1_cluster": [low, high],
        "inside_paper_wave1_cluster": low <= score <= high,
        "distance_to_paper_wave1_cluster_nats": distance,
        "within_0_1424_nats_of_paper_wave1_cluster": distance <= 0.1424,
    }


def environment_record() -> dict[str, object]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_names": [
            torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
        ],
    }


def summarize_branch_rows(branches: Sequence[dict[str, object]]) -> dict[str, object]:
    per_parent = {}
    for parent in (1, 2, 3, 4):
        rows = [row for row in branches if int(row["parent_seed"]) == parent]
        scores = [float(row["endpoint_score_nats"]) for row in rows]
        events = sum(bool(row["event_at_endpoint"]) for row in rows)
        interval = jeffreys_interval(events, len(rows)) if rows else None
        per_parent[str(parent)] = {
            "events": events,
            "total": len(rows),
            "event_fraction": events / len(rows) if rows else None,
            "jeffreys_95": list(interval) if interval else None,
            "endpoint_min": min(scores) if scores else None,
            "endpoint_max": max(scores) if scores else None,
            "all_inside_paper_wave1_cluster": (
                all(bool(row["cluster_assessment"]["inside_paper_wave1_cluster"]) for row in rows)
                if rows
                else None
            ),
            "all_within_0_1424": (
                all(
                    bool(row["cluster_assessment"]["within_0_1424_nats_of_paper_wave1_cluster"])
                    for row in rows
                )
                if rows
                else None
            ),
        }
    totals = [int(per_parent[str(parent)]["total"]) for parent in (1, 2, 3, 4)]
    events = [int(per_parent[str(parent)]["events"]) for parent in (1, 2, 3, 4)]
    exact = exact_homogeneity_test(totals, events) if all(total > 0 for total in totals) else None
    return {"per_parent": per_parent, "homogeneity_exact": exact}


def result_skeleton(
    wave: int,
    cfg: EffectiveConfig,
    branches: Sequence[dict[str, object]],
    expected_count: int,
    mode: str,
    config_notes: Sequence[str],
) -> dict[str, object]:
    completed_parent_counts = {
        str(parent): sum(int(row["parent_seed"]) == parent for row in branches)
        for parent in (1, 2, 3, 4)
    }
    result = {
        "schema_version": 1,
        "experiment": "Pythia 14M restarts under a moment-zeroing reset",
        "wave": wave,
        "mode": mode,
        "generated_at_utc": now_utc(),
        "run_status": "complete" if len(branches) == expected_count else "partial",
        "expected_branch_count": expected_count,
        "completed_branch_count": len(branches),
        "completed_parent_counts": completed_parent_counts,
        "config": asdict(cfg),
        "config_sha256": sha256_json(asdict(cfg)),
        "config_notes": list(config_notes),
        "branches": list(branches),
        "wave_summary": summarize_branch_rows(branches),
        "environment": environment_record(),
        "paper_reference_only": {
            "wave1_counts": {
                str(parent): {"events": counts[0], "total": counts[1]}
                for parent, counts in PAPER_WAVE1_COUNTS.items()
            },
            "wave1_clusters": {
                str(parent): list(bounds) for parent, bounds in PAPER_WAVE1_CLUSTERS.items()
            },
        },
    }
    if wave == 2 and all(completed_parent_counts[str(parent)] == 2 for parent in (1, 2, 3, 4)):
        wave2_summary = result["wave_summary"]["per_parent"]
        pooled_totals = []
        pooled_events = []
        for parent in (1, 2, 3, 4):
            old_events, old_total = PAPER_WAVE1_COUNTS[parent]
            pooled_totals.append(old_total + int(wave2_summary[str(parent)]["total"]))
            pooled_events.append(old_events + int(wave2_summary[str(parent)]["events"]))
        result["pooled_with_paper_reported_wave1"] = exact_homogeneity_test(
            pooled_totals, pooled_events
        )
        result["pooled_with_paper_reported_wave1"]["warning"] = (
            "Uses the paper-reported wave-1 outcome counts, not recovered wave-1 artifacts. "
            "Replace with the rerun wave-1 table for the final claim."
        )
    return result
