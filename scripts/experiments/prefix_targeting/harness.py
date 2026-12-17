"""Parent generation and the pulse batch rule used by prefix_experiment.py.

Each parent is trained on CPU from step 0 to step 100 with initialization and sampler seeds
equal to its seed, using configs/icl_panel.json with the device set to cpu.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import fields
from pathlib import Path

import torch

from committor_emergence import state as statelib
from committor_emergence.icl_config import ICLConfig
from committor_emergence.icl_train import make_icl_run, train_icl

CONFIG = Path(__file__).resolve().parents[3] / "configs" / "icl_panel.json"
CONFIG_HASH_CPU = "035fe1266b0f"
SOURCE_STEP = 100
BASE_K = 7
BOOST_K = 10


def configure_worker() -> None:
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def load_config(path: Path = CONFIG) -> ICLConfig:
    payload = json.loads(Path(path).read_text())
    allowed = {field.name for field in fields(ICLConfig)}
    if set(payload) != allowed:
        raise ValueError(f"config fields differ at {path}")
    payload["betas"] = tuple(payload["betas"])
    payload["device"] = "cpu"
    cfg = ICLConfig(**payload).validate()
    if cfg.hash() != CONFIG_HASH_CPU:
        raise RuntimeError(f"CPU config hash mismatch: {cfg.hash()}")
    return cfg


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare_fresh_parent(task: tuple[str, str]) -> dict:
    """Train one parent to step 100 and save config.json and early_state.pt."""
    configure_worker()
    parent, output_text = task
    output = Path(output_text)
    checkpoint_path = output / "early_state.pt"
    config_path = output / "config.json"
    seed = int(parent.removeprefix("seed_"))
    cfg = load_config()
    if checkpoint_path.exists() and config_path.exists():
        return {"parent": parent, "cached": True}
    output.mkdir(parents=True, exist_ok=True)
    config_path.write_text(cfg.to_json() + "\n")
    model, optimizer, sampler, data = make_icl_run(cfg, init_seed=seed, sampler_seed=seed)
    final_step, _detector, history = train_icl(
        cfg,
        model,
        optimizer,
        sampler,
        data,
        start_step=0,
        max_steps=SOURCE_STEP,
        stop_on_icl=False,
        ckpt_every=0,
    )
    if final_step != SOURCE_STEP or len(history) != 1 or history[-1]["step"] != SOURCE_STEP:
        raise RuntimeError(f"parent preparation failed: {parent}")
    if history[-1]["icl_score"] >= cfg.icl_acc_thresh:
        raise RuntimeError(f"parent has already acquired at step 100: {parent}")
    statelib.save(statelib.capture(model, optimizer, sampler, SOURCE_STEP), checkpoint_path)
    marker = {
        "parent": parent,
        "init_seed": seed,
        "sampler_seed": seed,
        "checkpoint_step": SOURCE_STEP,
        "config_hash_cpu": cfg.hash(),
        "early_row": history[-1],
        "checkpoint_file_sha256": _sha256_file(checkpoint_path),
    }
    (output / "prepared.json").write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n")
    return {"parent": parent, "cached": False, "icl_score": history[-1]["icl_score"]}


def coherent_batch(cfg, base_data, boosted_data, indices, action, slot_start):
    """Replace the slots of mappings BASE_K to BOOST_K - 1 with novel or familiar episodes."""
    batch_x = base_data.train_x[indices]
    batch_y = base_data.train_y[indices]
    slots = torch.arange(len(indices), dtype=torch.long) + slot_start
    target_mappings = slots.remainder(BOOST_K)
    replacement_mask = target_mappings >= BASE_K
    offsets = indices.detach().cpu().remainder(cfg.episodes_per_mapping)
    if action.startswith("novel_"):
        replacement_mappings = target_mappings
        source_data = boosted_data
    elif action.startswith("familiar_"):
        replacement_mappings = target_mappings.remainder(BASE_K)
        source_data = base_data
    else:
        raise ValueError(action)
    replacement_indices = (replacement_mappings * cfg.episodes_per_mapping + offsets)[
        replacement_mask
    ]
    result_x = batch_x.clone()
    result_y = batch_y.clone()
    result_x[replacement_mask] = source_data.train_x[replacement_indices]
    result_y[replacement_mask] = source_data.train_y[replacement_indices]
    return result_x, result_y, replacement_mask
