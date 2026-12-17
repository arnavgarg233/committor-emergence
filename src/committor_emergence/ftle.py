"""Lockstep finite-time divergence for exact-restart training states."""

import copy
import math

import torch
import torch.nn.functional as F

from . import state as statelib
from .metrics import _full_grid_logits
from .train import make_run


def _weight_distance(model_a, model_b):
    sq = 0.0
    state_b = model_b.state_dict()
    for name, value_a in model_a.state_dict().items():
        value_b = state_b[name]
        if not value_a.is_floating_point():
            continue
        delta = value_a.detach().float() - value_b.detach().float()
        sq += float(delta.square().sum())
    return math.sqrt(sq)


def _function_distance(cfg, model_a, model_b):
    logits_a = _full_grid_logits(cfg, model_a)
    logits_b = _full_grid_logits(cfg, model_b)
    delta = logits_a.detach().float() - logits_b.detach().float()
    return math.sqrt(float(delta.square().sum()))


def _kick_weights(model, eps, dir_seed):
    eps = float(eps)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"weight perturbation eps must be positive; got {eps}")
    gen = torch.Generator(device="cpu").manual_seed(int(dir_seed))
    directions = []
    norm_sq = 0.0
    for parameter in model.parameters():
        direction = torch.randn(parameter.shape, generator=gen, dtype=torch.float32, device="cpu")
        directions.append((parameter, direction))
        norm_sq += float(direction.double().square().sum())
    scale = eps / math.sqrt(norm_sq)
    with torch.no_grad():
        for parameter, direction in directions:
            parameter.add_(
                direction.to(device=parameter.device, dtype=parameter.dtype), alpha=scale
            )


def _train_step(model, opt, data, idx):
    train_x, train_y, _test_x, _test_y = data
    logits = model(train_x[idx])
    loss = F.cross_entropy(logits, train_y[idx])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def run_pair_divergence(cfg, ckpt, seed, T, *, protocol, perturb, func_every=10):
    """Advance two exact-restart branches in lockstep and log divergence."""
    if cfg.task != "modadd":
        raise ValueError("FTLE full-grid function distance requires task='modadd'")
    if int(T) != T or T < 0:
        raise ValueError(f"T must be a nonnegative integer; got {T}")
    if int(func_every) != func_every or func_every <= 0:
        raise ValueError(f"func_every must be a positive integer; got {func_every}")
    if protocol not in ("carry", "reset"):
        raise ValueError(f"unknown optimizer protocol {protocol!r}")

    model_a, opt_a, sampler_a, data_a = make_run(cfg, 0, 0)
    model_b, opt_b, sampler_b, data_b = make_run(cfg, 0, 0)
    state_a = dict(ckpt, opt=copy.deepcopy(ckpt["opt"]))
    state_b = dict(ckpt, opt=copy.deepcopy(ckpt["opt"]))
    statelib.restore(state_a, model_a, opt_a, sampler_a)
    statelib.restore(state_b, model_b, opt_b, sampler_b)
    if protocol == "reset":
        opt_a = statelib.reset_optimizer(model_a, cfg)
        opt_b = statelib.reset_optimizer(model_b, cfg)

    kind = "none" if perturb is None else perturb.get("kind")
    sampler_a.reseed(int(seed))
    if kind == "swap":
        pairs = [tuple(pair) for pair in perturb.get("pairs", ())]
        if not pairs:
            raise ValueError("swap perturbation requires at least one pair")
        sampler_b.reseed(int(seed), first_perm_swaps=pairs)
    else:
        sampler_b.reseed(int(seed))
    if kind == "weight":
        _kick_weights(model_b, perturb["eps"], perturb["dir_seed"])
    elif kind not in ("none", "swap"):
        raise ValueError(f"unknown perturbation kind {kind!r}")

    model_a.train()
    model_b.train()
    steps = list(range(int(T) + 1))
    d_w = [_weight_distance(model_a, model_b)]
    func_steps = [0]
    d_f = [_function_distance(cfg, model_a, model_b)]
    for step in range(1, int(T) + 1):
        idx_a = sampler_a.next_batch_idx()
        idx_b = sampler_b.next_batch_idx()
        _train_step(model_a, opt_a, data_a, idx_a)
        _train_step(model_b, opt_b, data_b, idx_b)
        d_w.append(_weight_distance(model_a, model_b))
        if step % int(func_every) == 0:
            func_steps.append(step)
            d_f.append(_function_distance(cfg, model_a, model_b))

    return {"steps": steps, "d_w": d_w, "func_steps": func_steps, "d_f": d_f}


def _prefix(values):
    out = [0.0]
    for value in values:
        out.append(out[-1] + value)
    return out


def _window_fit(prefixes, start, stop):
    px, py, pxx, pyy, pxy = prefixes
    n = stop - start

    def total(prefix):
        return prefix[stop] - prefix[start]

    sx, sy = total(px), total(py)
    centered_xx = total(pxx) - sx * sx / n
    centered_xy = total(pxy) - sx * sy / n
    centered_yy = max(0.0, total(pyy) - sy * sy / n)
    if centered_xx <= 0.0:
        raise ValueError("fit window has no step variation")
    slope = centered_xy / centered_xx
    residual = max(0.0, centered_yy - slope * centered_xy)
    r2 = 1.0 if centered_yy == 0.0 else 1.0 - residual / centered_yy
    return slope, r2


def _plain_step(value):
    return int(value) if float(value).is_integer() else float(value)


def fit_ftle(steps, dist):
    """Fit log-distance slope on the longest contiguous R-squared>=.98 window."""
    if len(steps) != len(dist):
        raise ValueError("steps and dist must have the same length")
    finite_dist = [float(d) for d in dist if math.isfinite(float(d))]
    if not finite_dist:
        raise ValueError("distance trace has no finite values")
    positive = [
        (float(step), math.log(float(distance)))
        for step, distance in zip(steps, dist)
        if math.isfinite(float(step)) and math.isfinite(float(distance)) and float(distance) > 0.0
    ]
    if len(positive) < 4:
        raise ValueError("FTLE fit requires at least four positive distances")

    xs = [point[0] for point in positive]
    ys = [point[1] for point in positive]
    prefixes = tuple(
        _prefix(values)
        for values in (
            xs,
            ys,
            [x * x for x in xs],
            [y * y for y in ys],
            [x * y for x, y in zip(xs, ys)],
        )
    )
    selected = None
    for length in range(len(positive), 3, -1):
        eligible_options = []
        for start in range(len(positive) - length + 1):
            stop = start + length
            slope, r2 = _window_fit(prefixes, start, stop)
            if r2 >= 0.98:
                growth = ys[stop - 1] - ys[start]
                eligible_options.append((growth, -start, start, stop, slope, r2))
        if eligible_options:
            selected = max(eligible_options)
            break
    if selected is None:
        raise ValueError("no log-linear FTLE window satisfies R^2 >= 0.98")
    _growth, _early, start, stop, slope, r2 = selected
    sat = max(finite_dist)
    first_positive = math.exp(positive[0][1])
    return {
        "lambda": slope,
        "r2": r2,
        "window": [_plain_step(positive[start][0]), _plain_step(positive[stop - 1][0])],
        "sat": sat,
        "stretch": math.log(sat / first_positive),
    }
