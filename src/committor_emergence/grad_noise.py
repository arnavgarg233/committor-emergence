"""Deterministic, direct minibatch-noise measurements for AdamW."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

CONTROL_VARIABLE = "adam_preconditioned_update_noise_rms"


def fixed_microbatch_indices(
    train_examples: int, microbatch_size: int, n_microbatches: int, *, seed: int
):
    """Return locally seeded, without-replacement index batches on CPU."""
    if train_examples <= 0:
        raise ValueError("train_examples must be positive")
    if not 0 < microbatch_size <= train_examples:
        raise ValueError("microbatch_size must be in [1, train_examples]")
    if n_microbatches < 2:
        raise ValueError("n_microbatches must be at least two")
    if seed < 0:
        raise ValueError("seed must be nonnegative")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    return tuple(
        torch.randperm(train_examples, generator=generator)[:microbatch_size]
        for _ in range(n_microbatches)
    )


def _cpu64(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_sparse:
        tensor = tensor.to_dense()
    return tensor.detach().cpu().double()


def _as_step(value) -> int:
    if torch.is_tensor(value):
        value = value.detach().cpu().item()
    return int(value)


def _adamw_update_for_gradient(
    optimizer: torch.optim.AdamW, parameter: torch.nn.Parameter, gradient: torch.Tensor, group: dict
) -> torch.Tensor:
    beta1, beta2 = (float(value) for value in group["betas"])
    learning_rate = float(group["lr"])
    epsilon = float(group["eps"])
    state = optimizer.state.get(parameter, {})
    old_mean = state.get("exp_avg")
    old_second = state.get("exp_avg_sq")
    if old_mean is None:
        old_mean_cpu = torch.zeros_like(gradient)
        old_second_cpu = torch.zeros_like(gradient)
        step = 0
    else:
        old_mean_cpu = _cpu64(old_mean)
        old_second_cpu = _cpu64(old_second)
        step = _as_step(state.get("step", 0))

    next_mean = old_mean_cpu.mul(beta1).add(gradient, alpha=1.0 - beta1)
    next_second = old_second_cpu.mul(beta2).addcmul(gradient, gradient, value=1.0 - beta2)
    if group.get("amsgrad", False):
        old_max = state.get("max_exp_avg_sq")
        old_max_cpu = torch.zeros_like(gradient) if old_max is None else _cpu64(old_max)
        next_second = torch.maximum(old_max_cpu, next_second)

    next_step = step + 1
    bias_correction1 = 1.0 - beta1**next_step
    bias_correction2 = 1.0 - beta2**next_step
    denominator = (next_second.sqrt() / math.sqrt(bias_correction2)).add(epsilon)
    return next_mean.div(bias_correction1).div(denominator).mul(learning_rate)


def _optimizer_groups(
    optimizer: torch.optim.AdamW, parameters: tuple[torch.nn.Parameter, ...]
) -> dict:
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError("measure_grad_noise requires torch.optim.AdamW")
    groups = {}
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            groups[id(parameter)] = group
    missing = [parameter for parameter in parameters if id(parameter) not in groups]
    if missing:
        raise ValueError("every measured parameter must belong to AdamW")
    return groups


def _covariance_trace(
    total_squared_norm: float, mean_vectors: list[torch.Tensor], n_microbatches: int
) -> tuple[float, float]:
    mean_squared_norm = sum(float(torch.sum(vector * vector).item()) for vector in mean_vectors)
    trace = total_squared_norm - n_microbatches * mean_squared_norm
    trace /= n_microbatches - 1
    # Float64 accumulation can still leave a tiny negative cancellation error.
    return max(0.0, trace), mean_squared_norm


def measure_grad_noise(
    model: torch.nn.Module,
    optimizer: torch.optim.AdamW,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    *,
    checkpoint_step: int,
    microbatch_size: int,
    n_microbatches: int,
    seed: int,
) -> dict:
    """Measure gradient and AdamW-update covariance at an immutable snapshot."""
    if checkpoint_step < 0:
        raise ValueError("checkpoint_step must be nonnegative")
    if train_x.ndim == 0 or train_y.ndim == 0 or len(train_x) != len(train_y):
        raise ValueError("train_x and train_y must be aligned nonempty batches")

    indices = fixed_microbatch_indices(len(train_x), microbatch_size, n_microbatches, seed=seed)
    parameters = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    if not parameters:
        raise ValueError("model has no trainable parameters")
    groups = _optimizer_groups(optimizer, parameters)
    mean_gradients = [torch.zeros_like(_cpu64(parameter)) for parameter in parameters]
    mean_updates = [torch.zeros_like(_cpu64(parameter)) for parameter in parameters]
    total_gradient_squared_norm = 0.0
    total_update_squared_norm = 0.0

    # autograd.grad returns tensors instead of assigning parameter.grad, so
    # neither model nor optimizer state is mutated by the measurement.
    for index in indices:
        device_index = index.to(train_x.device)
        logits = model(train_x.index_select(0, device_index))
        loss = F.cross_entropy(logits, train_y.index_select(0, device_index))
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        for position, (parameter, raw_gradient) in enumerate(zip(parameters, gradients)):
            gradient = (
                torch.zeros_like(mean_gradients[position])
                if raw_gradient is None
                else _cpu64(raw_gradient)
            )
            update = _adamw_update_for_gradient(
                optimizer, parameter, gradient, groups[id(parameter)]
            )
            mean_gradients[position].add_(gradient)
            mean_updates[position].add_(update)
            total_gradient_squared_norm += float(torch.sum(gradient * gradient).item())
            total_update_squared_norm += float(torch.sum(update * update).item())

    for vector in mean_gradients:
        vector.div_(n_microbatches)
    for vector in mean_updates:
        vector.div_(n_microbatches)
    gradient_trace, mean_gradient_squared_norm = _covariance_trace(
        total_gradient_squared_norm, mean_gradients, n_microbatches
    )
    update_trace, mean_update_squared_norm = _covariance_trace(
        total_update_squared_norm, mean_updates, n_microbatches
    )
    parameter_count = sum(parameter.numel() for parameter in parameters)
    update_noise_rms = math.sqrt(update_trace / parameter_count)
    mean_update_rms = math.sqrt(mean_update_squared_norm / parameter_count)

    return {
        "control_variable": CONTROL_VARIABLE,
        "control_variable_definition": (
            "RMS per-parameter standard deviation of direct next-step "
            "AdamW gradient updates across fixed microbatches"
        ),
        "checkpoint_step": int(checkpoint_step),
        "measurement_seed": int(seed),
        "microbatch_size": int(microbatch_size),
        "n_microbatches": int(n_microbatches),
        "parameter_count": int(parameter_count),
        "mean_minibatch_gradient_l2": math.sqrt(mean_gradient_squared_norm),
        "gradient_covariance_trace": gradient_trace,
        "mean_adam_preconditioned_update_l2": math.sqrt(mean_update_squared_norm),
        "mean_adam_preconditioned_update_rms": mean_update_rms,
        "adam_preconditioned_update_covariance_trace": update_trace,
        CONTROL_VARIABLE: update_noise_rms,
        "update_noise_to_mean_ratio": (
            update_noise_rms / mean_update_rms if mean_update_rms > 0.0 else None
        ),
    }
