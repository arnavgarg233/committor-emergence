"""Training, persistent events, and exact ICL branch continuation."""

import copy
import json
import os

import torch
import torch.nn.functional as F

from . import state as statelib
from .icl_model import ICLTransformer, ReddyICLTransformer, evaluate_icl
from .icl_task import build_icl_data
from .task import BatchSampler


def _build_run_model(cfg):
    if getattr(cfg, "task", "icl") == "reddy":
        return ReddyICLTransformer(cfg)
    return ICLTransformer(cfg)


def _build_run_data(cfg):
    if getattr(cfg, "task", "icl") == "reddy":
        from .reddy_task import build_reddy_data

        return build_reddy_data(cfg)
    return build_icl_data(cfg)


class RestartSafeAdamW(torch.optim.AdamW):
    """AdamW whose restored moments never alias the checkpoint object."""

    def load_state_dict(self, state_dict):
        return super().load_state_dict(copy.deepcopy(state_dict))


class PersistentEvent:
    """Threshold event credited to the first eval in a persistent window."""

    def __init__(self, threshold, persist_evals):
        if not 0 <= threshold <= 1:
            raise ValueError("event threshold must lie in [0, 1]")
        if persist_evals <= 0:
            raise ValueError("persist_evals must be positive")
        self.threshold = threshold
        self.persist_evals = persist_evals
        self.streak = 0
        self.window_start = None
        self.fired_at = None

    def update(self, step, score):
        if self.fired_at is not None:
            return
        if score >= self.threshold:
            if self.streak == 0:
                self.window_start = step
            self.streak += 1
            if self.streak >= self.persist_evals:
                self.fired_at = self.window_start
        else:
            self.streak = 0
            self.window_start = None


class DualBasinDetector:
    """Independent persistent first passages for ICL and memorization."""

    def __init__(self, icl_threshold, memorization_threshold, persist_evals):
        self.icl = PersistentEvent(icl_threshold, persist_evals)
        self.memorization = PersistentEvent(memorization_threshold, persist_evals)

    def update(self, step, *, icl_score, memorization_score):
        self.icl.update(step, icl_score)
        self.memorization.update(step, memorization_score)

    @property
    def icl_acquired_at(self):
        return self.icl.fired_at

    @property
    def memorized_at(self):
        return self.memorization.fired_at

    @property
    def first_basin(self):
        icl_at = self.icl_acquired_at
        memo_at = self.memorized_at
        if icl_at is None and memo_at is None:
            return None
        if icl_at is None:
            return "memorization"
        if memo_at is None:
            return "icl"
        if icl_at == memo_at:
            return "tie"
        return "icl" if icl_at < memo_at else "memorization"


def _write_config_once(cfg, run_dir):
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, "config.json")
    payload = cfg.to_json() + "\n"
    if os.path.exists(path):
        with open(path) as handle:
            if handle.read() != payload:
                raise FileExistsError(f"refusing to replace different config at {path}")
        return
    with open(path, "x") as handle:
        handle.write(payload)


def make_icl_run(cfg, init_seed, sampler_seed, run_dir=None):
    """Construct one run; only ``sampler_seed`` differs across siblings."""
    cfg.validate()
    torch.manual_seed(init_seed)
    model = _build_run_model(cfg).to(cfg.device)
    optimizer = RestartSafeAdamW(
        model.parameters(), lr=cfg.lr, betas=tuple(cfg.betas), weight_decay=cfg.weight_decay
    )
    data = _build_run_data(cfg).to(cfg.device)
    sampler = BatchSampler(len(data.train_x), cfg.batch_size, sampler_seed)
    if run_dir is not None:
        _write_config_once(cfg, run_dir)
    return model, optimizer, sampler, data


def _append_history(run_dir, row):
    with open(os.path.join(run_dir, "history.jsonl"), "a") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def train_icl(
    cfg,
    model,
    optimizer,
    sampler,
    data,
    start_step,
    max_steps,
    run_dir=None,
    log=None,
    stop_on_icl=False,
    ckpt_every=None,
):
    """Advance ICL training deterministically to an absolute step."""
    cfg.validate()
    if max_steps < start_step:
        raise ValueError("max_steps must be >= start_step")
    detector = DualBasinDetector(cfg.icl_acc_thresh, cfg.memorization_acc_thresh, cfg.persist_evals)
    history = []
    step = start_step
    checkpoint_interval = cfg.ckpt_every if ckpt_every is None else ckpt_every
    model.train()
    while step < max_steps:
        indices = sampler.next_batch_idx()
        logits = model(data.train_x[indices])
        loss = F.cross_entropy(logits, data.train_y[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        step += 1

        should_stop = False
        if step % cfg.eval_every == 0:
            scores = evaluate_icl(model, data, cfg)
            detector.update(step, **scores)
            row = {"step": step, "loss": loss.item(), **scores}
            history.append(row)
            if run_dir is not None:
                _append_history(run_dir, row)
            if log is not None:
                log(row)
            should_stop = stop_on_icl and detector.icl_acquired_at is not None

        if run_dir is not None and checkpoint_interval and step % checkpoint_interval == 0:
            checkpoint_path = os.path.join(run_dir, f"ckpt_{step:07d}.pt")
            if os.path.exists(checkpoint_path):
                raise FileExistsError(f"refusing to overwrite checkpoint {checkpoint_path}")
            statelib.save(statelib.capture(model, optimizer, sampler, step), checkpoint_path)
        if should_stop:
            break
    return step, detector, history


def continue_icl_branch(cfg, checkpoint, branch_seed, horizon, optimizer_protocol="carry"):
    """Continue one ICL branch under the declared episode-order kernel."""
    if horizon < 0:
        raise ValueError("horizon must be nonnegative")
    if optimizer_protocol not in {"carry", "reset"}:
        raise ValueError("optimizer_protocol must be either 'carry' or 'reset'")
    model, optimizer, sampler, data = make_icl_run(cfg, init_seed=0, sampler_seed=0)
    start = statelib.restore(checkpoint, model, optimizer, sampler)
    if optimizer_protocol == "reset":
        optimizer = statelib.reset_optimizer(model, cfg)
    sampler.reseed(branch_seed)
    grace = (cfg.persist_evals - 1) * cfg.eval_every
    _, detector, _ = train_icl(
        cfg,
        model,
        optimizer,
        sampler,
        data,
        start_step=start,
        max_steps=start + horizon + grace,
        stop_on_icl=True,
    )

    relative = None if detector.icl_acquired_at is None else detector.icl_acquired_at - start
    acquired = relative is not None and relative <= horizon
    memorized_relative = None if detector.memorized_at is None else detector.memorized_at - start
    if memorized_relative is not None and memorized_relative > horizon:
        memorized_relative = None
    return {
        "icl_acquired": acquired,
        "grokked": acquired,
        "step_to_event": relative if acquired else None,
        "memorized_at": memorized_relative,
    }
