#!/usr/bin/env python3
"""Screen and steer Pythia 14M parents under the wave protocol.

One invocation runs a list of branch specs sequentially. Each spec is
PARENT:STEP:ARM:ORDERSEED[:INJECTSEED], e.g. 5:1000:control:20272051, 4:512:pulse:20273041,
4:512:sham:20274041:20273041 (a sham names the order seed of its paired pulse branch, so both
draw the same injected segments).
Arms: control (plain reset restart), pulse (repeated-segment injection for the first 50
updates), sham (the same injected sequences unigram-shuffled). Everything else comes from
protocol.py beside this script.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from protocol import (
    BRANCH_UPDATES,
    EffectiveConfig,
    SyntheticRecordStream,
    TokenRecordStream,
    atomic_write_json,
    build_probe,
    environment_record,
    induction_score,
    load_parent_model,
    load_tiny_parent,
    now_utc,
    sha256_file,
    sha256_json,
    train_branch,
)

ROOT = Path(__file__).resolve().parents[1]
INJECT_UPDATES = 50
INJECT_MICRO_BATCHES = 5  # 5 of 16 micro batches = 160 of 512 sequences per update
INJECT_PERIOD = 48
ARMS = ("control", "pulse", "sham")


class InjectedStream:
    """Wrap a base record stream; replace the first INJECT_MICRO_BATCHES micro batches of the
    first INJECT_UPDATES updates with repeated-segment (pulse) or shuffled (sham) sequences.
    The base stream is consumed identically in every arm."""

    def __init__(self, base, cfg: EffectiveConfig, arm: str, inject_seed: int) -> None:
        self.base = base
        self.cfg = cfg
        self.arm = arm
        self.micro_per_update = cfg.global_batch_sequences // cfg.micro_batch_sequences
        self.micro_index = 0
        # Segment generator is shared by a pulse branch and its paired sham branch (same
        # inject_seed), so the sham sees the same segments; the sham permutation uses a
        # separate generator so the segment generator state stays identical across the pair.
        self.generator = torch.Generator(device="cpu").manual_seed(1000 * inject_seed + 7)
        self.shuffle_generator = torch.Generator(device="cpu").manual_seed(1000 * inject_seed + 8)
        self.injected_sequences = 0

    def _segment_sequence(self) -> torch.Tensor:
        seg = torch.randperm(self.cfg.vocab_size, generator=self.generator)[:INJECT_PERIOD]
        reps = -(-self.cfg.sequence_length // INJECT_PERIOD)
        seq = seg.repeat(reps)[: self.cfg.sequence_length]
        if self.arm == "sham":
            seq = seq[torch.randperm(self.cfg.sequence_length, generator=self.shuffle_generator)]
        return seq

    def next(self, count: int) -> torch.Tensor:
        tokens = self.base.next(count)
        update_index = self.micro_index // self.micro_per_update
        micro_in_update = self.micro_index % self.micro_per_update
        self.micro_index += 1
        if (
            self.arm != "control"
            and update_index < INJECT_UPDATES
            and micro_in_update < INJECT_MICRO_BATCHES
        ):
            rows = torch.stack([self._segment_sequence() for _ in range(count)])
            self.injected_sequences += count
            return rows.to(tokens.dtype)
        return tokens

    @property
    def position(self):
        return self.base.position

    @property
    def order_sha256(self):
        return self.base.order_sha256


SECONDARY_PROBES = (
    # name, half length, seed. Fixed in advance; none shares the pulse period 48 or seed 1729.
    ("random_half24_seed1730", 24, 1730),
    ("random_half96_seed1731", 96, 1731),
)
NATURAL_PROBE_SEED = 1732


def natural_probe(data_file: Path, n_sequences: int, half_length: int, seed: int) -> torch.Tensor:
    """Repeated natural-text spans: 48-token Pile segments from fixed random offsets, doubled."""
    array = np.memmap(data_file, mode="r", dtype="<u2")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    offsets = torch.randint(0, len(array) - half_length, (n_sequences,), generator=generator)
    rows = []
    for offset in offsets.tolist():
        values = torch.from_numpy(np.asarray(array[offset : offset + half_length], dtype=np.int64))
        rows.append(torch.cat((values, values)))
    return torch.stack(rows)


def secondary_readouts(model, cfg: EffectiveConfig, device, data_file):
    out = {}
    for name, half, seed in SECONDARY_PROBES:
        probe = build_probe(cfg.vocab_size, cfg.probe_n_sequences, half, seed)
        out[name] = induction_score(model, probe, half, device)
    if data_file is not None:
        probe = natural_probe(
            Path(data_file), cfg.probe_n_sequences, cfg.probe_half_length, NATURAL_PROBE_SEED
        )
        out[f"natural_half{cfg.probe_half_length}_seed{NATURAL_PROBE_SEED}"] = induction_score(
            model, probe, cfg.probe_half_length, device
        )
    return out


def parse_specs(values):
    specs = []
    for value in values:
        fields = value.split(":")
        parent, step, arm, seed = int(fields[0]), int(fields[1]), fields[2], int(fields[3])
        inject_seed = int(fields[4]) if len(fields) > 4 else seed
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm}")
        if step not in (512, 1000):
            raise ValueError("parent step must be 512 or 1000")
        if arm == "sham" and inject_seed == seed:
            raise ValueError("a sham spec must name the order seed of its paired pulse branch")
        specs.append((parent, step, arm, seed, inject_seed))
    if len({s[3] for s in specs}) != len(specs):
        raise ValueError("order seeds must be unique within a spec list")
    return specs


def main(argv=None) -> int:
    global INJECT_UPDATES, INJECT_MICRO_BATCHES
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--specs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-root", type=Path, default=ROOT / "inputs" / "models")
    ap.add_argument(
        "--data-file",
        type=Path,
        default=ROOT / "inputs" / "data" / "document-00000-of-00020.first-12GiB.bin",
    )
    ap.add_argument("--device", default="auto")
    ap.add_argument("--skip-data-hash", action="store_true")
    ap.add_argument(
        "--smoke-tiny", action="store_true", help="TEST ONLY: tiny random model, synthetic tokens"
    )
    ap.add_argument("--max-steps", type=int, default=None, help="TEST ONLY")
    ap.add_argument(
        "--inject-updates",
        type=int,
        default=INJECT_UPDATES,
        help="dose: updates with injection",
    )
    ap.add_argument(
        "--inject-micro",
        type=int,
        default=INJECT_MICRO_BATCHES,
        help="dose: micro batches replaced per update, of 16",
    )
    args = ap.parse_args(argv)
    INJECT_UPDATES, INJECT_MICRO_BATCHES = args.inject_updates, args.inject_micro
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    specs = parse_specs(args.specs)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "branches").mkdir(exist_ok=True)
    test_only = bool(args.smoke_tiny or args.max_steps is not None)
    if not test_only and device.type != "cuda":
        raise RuntimeError("full protocol requires a CUDA GPU")
    data_sha = None
    if not test_only and not args.skip_data_hash:
        data_sha = sha256_file(args.data_file)
    for parent, step, arm, seed, inject_seed in specs:
        dest = args.out / "branches" / f"parent{parent}_step{step}_{arm}_order{seed}.json"
        if dest.is_file():
            print(f"SKIP complete {dest.name}", flush=True)
            continue
        cfg = EffectiveConfig(
            parent_step=step,
            endpoint_step=step + BRANCH_UPDATES,
            threshold_rule=f"score <= -2.5 nats at global step {step + BRANCH_UPDATES}",
            clock_rule=f"learning-rate schedule and global iteration continue from step {step}",
        )
        if args.smoke_tiny:
            cfg = replace(
                cfg,
                branch_updates=args.max_steps or 3,
                endpoint_step=step + (args.max_steps or 3),
                global_batch_sequences=64,
                micro_batch_sequences=4,
                sequence_length=96,
                probe_n_sequences=8,
                probe_half_length=8,
                vocab_size=97,
            )
        elif args.max_steps is not None:
            cfg = replace(cfg, branch_updates=args.max_steps, endpoint_step=step + args.max_steps)
        required = cfg.branch_updates * cfg.global_batch_sequences
        if args.smoke_tiny:
            model = load_tiny_parent(parent, cfg.vocab_size)
            parent_sha = None
            base = SyntheticRecordStream(cfg.sequence_length, required, seed, cfg.vocab_size)
            source = "random TinyCausalLM"
        else:
            directory = args.model_root / f"seed{parent}_step{step}"
            model = load_parent_model(directory)
            weight_files = sorted(
                p for p in directory.iterdir() if p.suffix in (".bin", ".safetensors")
            )
            parent_sha = {p.name: sha256_file(p) for p in weight_files}
            base = TokenRecordStream(args.data_file, cfg.sequence_length, required, seed)
            source = str(directory.resolve())
        stream = InjectedStream(base, cfg, arm, inject_seed)
        score_steps = [step + 125, step + 500, step + 625, step + cfg.branch_updates]
        print(
            f"START parent={parent} step={step} arm={arm} order_seed={seed} updates={cfg.branch_updates} device={device}",
            flush=True,
        )
        trajectory, verification = train_branch(model, stream, cfg, device, score_steps)
        endpoint = float(trajectory[-1]["score_nats"])
        secondary = secondary_readouts(
            model, cfg, device, args.data_file if not args.smoke_tiny else None
        )
        weights_path = args.out / "weights" / (dest.stem + ".pt")
        weights_path.parent.mkdir(exist_ok=True)
        torch.save({k: v.detach().to("cpu") for k, v in model.state_dict().items()}, weights_path)
        record = {
            "schema_version": 1,
            "experiment": "committor-steer-2026-09-16",
            "protocol": "steering-appendix-F",
            "parent_seed": parent,
            "parent_step": step,
            "arm": arm,
            "data_order_seed": seed,
            "parent_source": source,
            "started_from_global_step": cfg.parent_step,
            "ended_at_global_step": cfg.endpoint_step,
            "endpoint_score_nats": endpoint,
            "event_at_endpoint": endpoint <= cfg.threshold_nats,
            "threshold_nats": cfg.threshold_nats,
            "injection": {
                "updates": INJECT_UPDATES if arm != "control" else 0,
                "micro_batches_per_update": INJECT_MICRO_BATCHES if arm != "control" else 0,
                "sequences_injected": stream.injected_sequences,
                "period": INJECT_PERIOD,
                "inject_seed": inject_seed,
                "segment_generator_seed": 1000 * inject_seed + 7,
                "shuffle_generator_seed": 1000 * inject_seed + 8 if arm == "sham" else None,
            },
            "secondary_readouts_at_endpoint": secondary,
            "final_weights_file": str(weights_path.name),
            "final_weights_sha256": sha256_file(weights_path),
            "parent_weights_sha256": parent_sha,
            "config_sha256": sha256_json(asdict(cfg)),
            "argv": sys.argv,
            "trajectory": trajectory,
            "verification": verification,
            "config": cfg.__dict__,
            "data_sha256": data_sha,
            "test_only": test_only,
            "environment": environment_record(),
            "generated_at_utc": now_utc(),
        }
        atomic_write_json(dest, record)
        print(
            f"DONE parent={parent} step={step} arm={arm} order_seed={seed} score={endpoint:.6f} event={endpoint <= cfg.threshold_nats} seconds={verification['elapsed_seconds']:.1f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
