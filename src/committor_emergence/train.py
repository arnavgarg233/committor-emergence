"""Training loop, persistent-event detector, and branch continuation."""

import json
import os

import torch
import torch.nn.functional as F

from . import state as statelib
from .model import accuracy, build_model
from .task import BatchSampler, build_dataset


class EventDetector:
    """Persistent task event, firing at the first eval in its window."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.streak = 0
        self.window_start = None
        self.fired_at = None

    def update(self, step, train_acc=None, test_acc=None, *, icl=None):
        if self.fired_at is not None:
            return
        if self.cfg.task == "lm":
            if icl is None:
                raise ValueError("LM event updates require icl")
            ok = icl >= self.cfg.icl_thresh
        else:
            if train_acc is None or test_acc is None:
                raise ValueError("classification event updates require train/test accuracy")
            ok = train_acc >= self.cfg.train_acc_thresh and test_acc >= self.cfg.test_acc_thresh
        if ok:
            if self.streak == 0:
                self.window_start = step
            self.streak += 1
            if self.streak >= self.cfg.persist_evals:
                self.fired_at = self.window_start
        else:
            self.streak = 0
            self.window_start = None


def make_run(cfg, init_seed, sampler_seed, run_dir=None):
    """Build (model, opt, sampler, data) with declared seeds."""
    torch.manual_seed(init_seed)
    model = build_model(cfg).to(cfg.device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=tuple(cfg.betas), weight_decay=cfg.weight_decay
    )
    dev = cfg.device
    if cfg.task == "lm":
        from .task_text import (
            DocumentOrderSampler,
            TextDataset,
            build_text_dataset,
        )

        built = build_text_dataset(cfg)
        data = TextDataset(
            built.train,
            built.heldout,
            built.heldout_x.to(dev),
            built.heldout_y.to(dev),
        )
        sampler = DocumentOrderSampler(len(built.train), cfg.batch_size, sampler_seed)
    else:
        tr_x, tr_y, te_x, te_y = build_dataset(cfg)
        data = (tr_x.to(dev), tr_y.to(dev), te_x.to(dev), te_y.to(dev))
        sampler = BatchSampler(len(tr_x), cfg.batch_size, sampler_seed)
    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            f.write(cfg.to_json())
    return model, opt, sampler, data


def train(
    cfg,
    model,
    opt,
    sampler,
    data,
    start_step,
    max_steps,
    run_dir=None,
    log=None,
    stop_on_event=False,
    ckpt_every=None,
    eval_hook=None,
    max_examples=None,
):
    """Advance training from start_step to max_steps (absolute)."""
    det = EventDetector(cfg)
    hist = []
    ckpt_every = ckpt_every if ckpt_every is not None else cfg.ckpt_every
    is_lm = cfg.task == "lm"
    if max_examples is not None:
        if is_lm:
            raise ValueError(
                "max_examples is classification-only; use token budgets for LM training"
            )
        if max_examples < 0:
            raise ValueError("max_examples must be nonnegative")
    examples_seen = 0
    if is_lm:
        from .metrics_lm import evaluate_icl

        token_step = cfg.batch_size * cfg.ctx
        if cfg.total_tokens < token_step:
            raise ValueError("total_tokens must cover at least one LM optimizer step")
        max_steps = min(max_steps, cfg.total_tokens // token_step)
    else:
        tr_x, tr_y, te_x, te_y = data
    step = start_step
    model.train()
    while step < max_steps:
        if max_examples is not None and examples_seen >= max_examples:
            break
        if is_lm:
            x, y = sampler.next_batch(data.train, cfg.ctx, cfg.device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        else:
            if max_examples is None:
                idx = sampler.next_batch_idx()
            else:
                idx = sampler.next_batch_idx(max_size=max_examples - examples_seen)
                examples_seen += len(idx)
            logits = model(tr_x[idx])
            loss = F.cross_entropy(logits, tr_y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        step += 1

        if step % cfg.eval_every == 0:
            if is_lm:
                lm_metrics = evaluate_icl(
                    model, data.heldout_x, data.heldout_y, cfg.icl_early_window, cfg.icl_late_window
                )
                det.update(step, icl=lm_metrics["icl"])
                hist.append({"step": step, "loss": loss.item(), **lm_metrics})
                if eval_hook is not None:
                    hist[-1].update(eval_hook(model))
            else:
                tr_a = accuracy(model, tr_x, tr_y)
                te_a = accuracy(model, te_x, te_y)
                det.update(step, tr_a, te_a)
                hist.append(
                    {"step": step, "loss": loss.item(), "train_acc": tr_a, "test_acc": te_a}
                )
            if log:
                log(hist[-1])
            if stop_on_event and det.fired_at is not None:
                break

        if run_dir and step % ckpt_every == 0:
            statelib.save(
                statelib.capture(model, opt, sampler, step),
                os.path.join(run_dir, f"ckpt_{step:07d}.pt"),
            )

    if run_dir:
        with open(os.path.join(run_dir, "history.jsonl"), "a") as f:
            for h in hist:
                f.write(json.dumps(h) + "\n")
    if max_examples is not None:
        # Invocation metadata only: keeping this out of BatchSampler state
        # leaves existing checkpoints and default trajectories unchanged.
        sampler._last_train_examples_seen = examples_seen
    return step, det, hist


def continue_branch(cfg, ckpt, branch_seed, horizon, optimizer_protocol="carry"):
    """One stochastic continuation branch from a full training state."""
    model, opt, sampler, data = make_run(cfg, init_seed=0, sampler_seed=0)
    start = statelib.restore(ckpt, model, opt, sampler)
    if optimizer_protocol == "reset":
        opt = statelib.reset_optimizer(model, cfg)
    sampler.reseed(branch_seed)  # branches differ only in data order
    # an event that starts by H may need evaluations past H to confirm persistence
    grace = (cfg.persist_evals - 1) * cfg.eval_every
    end, det, _ = train(
        cfg,
        model,
        opt,
        sampler,
        data,
        start_step=start,
        max_steps=start + horizon + grace,
        stop_on_event=True,
    )
    rel = None if det.fired_at is None else det.fired_at - start
    grokked = rel is not None and rel <= horizon
    return {"grokked": grokked, "step_to_event": rel if grokked else None}


def estimate_committor(
    cfg, ckpt, n_branches, horizon, seed0=10_000, optimizer_protocol="carry", progress=None
):
    """q_hat_H with per-branch records."""
    outcomes = []
    for b in range(n_branches):
        r = continue_branch(cfg, ckpt, seed0 + b, horizon, optimizer_protocol)
        outcomes.append(r)
        if progress:
            progress(b, r)
    k = sum(o["grokked"] for o in outcomes)
    return {"k": k, "B": n_branches, "q_hat": k / n_branches, "outcomes": outcomes}
