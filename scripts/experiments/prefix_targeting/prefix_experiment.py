#!/usr/bin/env python3
"""Committor targeting against a cheap own-prefix rule on the 72 ICL panel parents (CPU).

Stages, run in this order:
  prepare  train each parent from step 0 to step 100 (seeds equal to the parent seed) and
           write sources/<parent>/config.json and early_state.pt beside this script;
  measure  16 reset branches, the own trajectory with a state saved at PREFIX_STEP, and the
           pulse at step 100, for every parent;
  late     the pulse at PREFIX_STEP from the saved own state;
  smoke    one task of each kind on the first parent.
Outputs go to out/<parent>/; analyze_prefix.py summarizes them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import time
from dataclasses import replace
from pathlib import Path

import harness
import torch.nn.functional as F

from committor_emergence import state as statelib
from committor_emergence.icl_model import evaluate_icl
from committor_emergence.icl_task import build_icl_data
from committor_emergence.icl_train import DualBasinDetector, continue_icl_branch, make_icl_run

HERE = Path(__file__).resolve().parent

STUDY = "committor-prefix-targeting-20260917-v1"
COHORT = [
    f"seed_{s}" for block in ((1400, 1424), (1500, 1524), (1600, 1624)) for s in range(*block)
]
SOURCE_STEP, HORIZON_END, B = 100, 10_000, 16
PREFIX_STEP = (
    2_600  # first evaluation step at or after a quarter of the 9,900-update horizon (2,575)
)
PULSE_UPDATES = 50
ACTION = "novel_coherent"
OUT = HERE / "out"


def seed_for(parent: str, role: str, branch: int | None = None) -> int:
    f = [STUDY, parent, role] + ([str(branch)] if branch is not None else [])
    return int.from_bytes(hashlib.sha256("|".join(f).encode()).digest()[:8], "big") >> 1


def source_dir(parent):
    return HERE / "sources" / parent


def write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    os.replace(tmp, path)


def load_source(parent):
    cfg = harness.load_config(source_dir(parent) / "config.json")
    ckpt = statelib.load(source_dir(parent) / "early_state.pt")
    assert ckpt.get("step") == SOURCE_STEP
    return cfg, ckpt


def pulse_then_continue(cfg, checkpoint, parent, start_step, deployment_seed):
    """Apply the novel-coherent pulse for PULSE_UPDATES from `checkpoint` (at start_step), then carry-continue
    with a reseeded sampler to HORIZON_END. Mirrors materialize_endpoint_worker with a configurable start."""
    model, optimizer, sampler, base_data = make_icl_run(cfg, init_seed=0, sampler_seed=0)
    restored = statelib.restore(checkpoint, model, optimizer, sampler)
    assert restored == start_step
    boosted = build_icl_data(replace(cfg, n_train_mappings=harness.BOOST_K).validate()).to("cpu")
    step, slot_start, replaced = start_step, 0, 0
    model.train()
    while step < start_step + PULSE_UPDATES:
        indices = sampler.next_batch_idx()
        bx, by, mask = harness.coherent_batch(cfg, base_data, boosted, indices, ACTION, slot_start)
        replaced += int(mask.sum())
        logits = model(bx)
        loss = F.cross_entropy(logits, by)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        step += 1
        slot_start += len(indices)
    post = statelib.capture(model, optimizer, sampler, step)
    res = continue_icl_branch(
        cfg, post, deployment_seed, HORIZON_END - step, optimizer_protocol="carry"
    )
    return {
        "pulse_start": start_step,
        "pulse_updates": PULSE_UPDATES,
        "rows_replaced": replaced,
        "outcome": int(res["icl_acquired"]),
        "event_step_absolute": None
        if res["step_to_event"] is None
        else step + res["step_to_event"],
        "deployment_seed": deployment_seed,
    }


def own_trajectory(cfg, checkpoint, save_at: Path):
    """Carry optimizer and the parent's own sampler stream from step 100 to HORIZON_END, one detector,
    saving the state at PREFIX_STEP."""
    model, optimizer, sampler, data = make_icl_run(cfg, init_seed=0, sampler_seed=0)
    step = statelib.restore(checkpoint, model, optimizer, sampler)
    assert step == SOURCE_STEP
    detector = DualBasinDetector(cfg.icl_acc_thresh, cfg.memorization_acc_thresh, cfg.persist_evals)
    grace = (cfg.persist_evals - 1) * cfg.eval_every
    model.train()
    saved = False
    score_at_prefix = None
    while step < HORIZON_END + grace:
        indices = sampler.next_batch_idx()
        logits = model(data.train_x[indices])
        loss = F.cross_entropy(logits, data.train_y[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        step += 1
        if step % cfg.eval_every == 0:
            scores = evaluate_icl(model, data, cfg)
            detector.update(step, **scores)
            if step == PREFIX_STEP:
                statelib.save(statelib.capture(model, optimizer, sampler, step), save_at)
                saved = True
                score_at_prefix = scores["icl_score"]
            if detector.icl_acquired_at is not None and step >= PREFIX_STEP and saved:
                break
    assert saved
    ev = detector.icl_acquired_at
    return {
        "outcome": int(ev is not None and ev <= HORIZON_END),
        "event_step_absolute": ev if (ev is not None and ev <= HORIZON_END) else None,
        "acquired_by_prefix_step": int(ev is not None and ev <= PREFIX_STEP),
        "icl_score_at_prefix_step": score_at_prefix,
    }


def worker(task):
    harness.configure_worker()
    kind, parent, branch = task
    out = OUT / parent / (f"{kind}.json" if branch is None else f"{kind}_{branch:02d}.json")
    if out.exists():
        return (kind, parent, branch, "cached")
    (OUT / parent).mkdir(parents=True, exist_ok=True)
    cfg, ckpt = load_source(parent)
    t0 = time.perf_counter()
    row = {"study": STUDY, "parent": parent, "kind": kind}
    if kind == "reset":
        res = continue_icl_branch(
            cfg,
            ckpt,
            seed_for(parent, "reset", branch),
            HORIZON_END - SOURCE_STEP,
            optimizer_protocol="reset",
        )
        row.update(
            {
                "branch": branch,
                "outcome": int(res["icl_acquired"]),
                "event_step_absolute": None
                if res["step_to_event"] is None
                else SOURCE_STEP + res["step_to_event"],
            }
        )
    elif kind == "own":
        row.update(own_trajectory(cfg, ckpt, OUT / parent / f"own_state_{PREFIX_STEP}.pt"))
    elif kind == "pulse100":
        row.update(
            pulse_then_continue(cfg, ckpt, parent, SOURCE_STEP, seed_for(parent, "deployment"))
        )
    elif kind == "pulse_prefix":
        late = statelib.load(OUT / parent / f"own_state_{PREFIX_STEP}.pt")
        assert late.get("step") == PREFIX_STEP
        row.update(
            pulse_then_continue(cfg, late, parent, PREFIX_STEP, seed_for(parent, "deployment"))
        )
    row["elapsed_seconds"] = time.perf_counter() - t0
    write_json(out, row)
    return (kind, parent, branch, round(row["elapsed_seconds"], 1))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--stage",
        required=True,
        choices=["prepare", "measure", "late", "smoke"],
        help="run prepare first; measure and late need sources/<parent>/ from it",
    )
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--parents", nargs="*")
    a = ap.parse_args()
    parents = a.parents or COHORT
    if a.stage == "prepare":
        for p in parents:
            print(harness.prepare_fresh_parent((p, str(source_dir(p)))), flush=True)
        return
    if a.stage == "smoke":
        for t in [
            ("reset", parents[0], 0),
            ("own", parents[0], None),
            ("pulse100", parents[0], None),
            ("pulse_prefix", parents[0], None),
        ]:
            print(worker(t), flush=True)
        return
    tasks = []
    if a.stage == "measure":
        for p in parents:
            tasks += [("own", p, None), ("pulse100", p, None)] + [("reset", p, b) for b in range(B)]
    else:
        tasks = [("pulse_prefix", p, None) for p in parents]
    done = 0
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for r in pool.imap_unordered(worker, tasks, chunksize=1):
            done += 1
            if done % 25 == 0 or done == len(tasks):
                print(f"{done}/{len(tasks)} {r} {time.perf_counter() - t0:.0f}s", flush=True)
    print("STAGE DONE", a.stage, flush=True)


if __name__ == "__main__":
    main()
