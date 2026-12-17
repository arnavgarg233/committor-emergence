"""Parameter recombination paths and their controls."""

import torch


def _flat(sd):
    return torch.cat([v.flatten() for v in sd.values() if torch.is_floating_point(v)])


def _merge_map(sd_a, fn):
    return {k: fn(k, v) if torch.is_floating_point(v) else v.clone() for k, v in sd_a.items()}


def _validate_merge_inputs(sd_a, sd_b, prefixes):
    if set(sd_a) != set(sd_b):
        raise ValueError("state_dicts must have the same state_dict keys")
    if isinstance(prefixes, str):
        prefixes = (prefixes,)
    else:
        prefixes = tuple(prefixes)
    if not prefixes or any(not isinstance(prefix, str) or not prefix for prefix in prefixes):
        raise ValueError("prefixes must be a nonempty sequence of strings")
    for key, value in sd_a.items():
        other = sd_b[key]
        if value.shape != other.shape or value.dtype != other.dtype:
            raise ValueError(
                f"state_dict tensor mismatch for {key!r}: "
                f"{tuple(value.shape)}/{value.dtype} vs "
                f"{tuple(other.shape)}/{other.dtype}"
            )
    return prefixes


def _in_block(key, prefixes):
    return any(key == prefix or key.startswith(prefix) for prefix in prefixes)


def transplant(sd_base, sd_source, prefixes):
    """Copy one named block from ``sd_source`` into ``sd_base``."""
    prefixes = _validate_merge_inputs(sd_base, sd_source, prefixes)
    if not any(_in_block(key, prefixes) for key in sd_base):
        raise ValueError(f"no state_dict keys match prefixes {prefixes!r}")
    return {
        key: (sd_source[key].clone() if _in_block(key, prefixes) else value.clone())
        for key, value in sd_base.items()
    }


def block_distance(sd_a, sd_b, prefixes) -> float:
    """Return the floating-parameter L2 distance in one named block."""
    prefixes = _validate_merge_inputs(sd_a, sd_b, prefixes)
    deltas = [
        (sd_a[key] - sd_b[key]).reshape(-1)
        for key in sd_a
        if _in_block(key, prefixes) and torch.is_floating_point(sd_a[key])
    ]
    if not deltas:
        raise ValueError(f"no floating state_dict keys match {prefixes!r}")
    return torch.cat(deltas).norm().item()


def norm_matched_transplant(sd_base, sd_source, prefixes):
    """Transplant source directions after matching every tensor norm to base."""
    prefixes = _validate_merge_inputs(sd_base, sd_source, prefixes)
    matched_source = layerwise_norm_match(sd_source, sd_base)
    return transplant(sd_base, matched_source, prefixes)


def random_block_delta_control(sd_base, sd_ref, prefixes, seed: int):
    """Add a deterministic random block delta with matched L2 distance."""
    prefixes = _validate_merge_inputs(sd_base, sd_ref, prefixes)
    keys = [
        key
        for key, value in sd_base.items()
        if _in_block(key, prefixes) and torch.is_floating_point(value)
    ]
    if not keys:
        raise ValueError(f"no floating state_dict keys match {prefixes!r}")
    distance = block_distance(sd_base, sd_ref, prefixes)
    out = {key: value.clone() for key, value in sd_base.items()}
    if distance == 0:
        return out

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    noise = {
        key: torch.randn(
            sd_base[key].shape,
            generator=generator,
            dtype=sd_base[key].dtype,
            device="cpu",
        ).to(sd_base[key].device)
        for key in keys
    }
    noise_norm = torch.cat([noise[key].reshape(-1) for key in keys]).norm()
    scale = distance / noise_norm
    for key in keys:
        out[key] = sd_base[key] + noise[key] * scale
    return out


def global_norm(sd) -> float:
    return _flat(sd).norm().item()


def interpolate(sd_a, sd_b, alpha: float):
    """Primary path: theta_alpha = (1-alpha) A + alpha B."""
    return _merge_map(sd_a, lambda k, v: (1 - alpha) * v + alpha * sd_b[k])


def slerp(sd_a, sd_b, alpha: float):
    """Norm-preserving spherical path over the global parameter vector."""
    a, b = _flat(sd_a), _flat(sd_b)
    na, nb = a.norm(), b.norm()
    ah, bh = a / na, b / nb
    omega = torch.acos(torch.clamp(ah @ bh, -1 + 1e-7, 1 - 1e-7))
    d = (torch.sin((1 - alpha) * omega) * ah + torch.sin(alpha * omega) * bh) / torch.sin(omega)
    r = (1 - alpha) * na + alpha * nb
    v = d * r
    return _unflatten_like(v, sd_a)


def global_norm_rescale(sd, target_norm: float):
    """Control: rescale ALL params so global L2 matches target (e.g."""
    s = target_norm / global_norm(sd)
    return _merge_map(sd, lambda k, v: v * s)


def layerwise_norm_match(sd, sd_ref):
    """Control: per-tensor rescale of sd so every tensor's norm matches sd_ref's (the child's)."""

    def match(k, v):
        n, nr = v.norm(), sd_ref[k].norm()
        return v * (nr / n) if n > 0 else v.clone()

    return _merge_map(sd, match)


def random_direction_control(sd, distance: float, seed: int):
    """Displace sd in a random Gaussian direction by a given L2 distance."""
    g = torch.Generator().manual_seed(seed)
    noise = {
        k: torch.randn(v.shape, generator=g, dtype=v.dtype)
        for k, v in sd.items()
        if torch.is_floating_point(v)
    }
    n = _flat(noise).norm()
    return _merge_map(sd, lambda k, v: v + noise[k] * (distance / n))


def swa(sds):
    """Control: same-trajectory checkpoint average (SWA analogue)."""
    return _merge_map(sds[0], lambda k, v: torch.stack([sd[k] for sd in sds]).mean(0))


def pair_distance(sd_a, sd_b) -> float:
    return (_flat(sd_a) - _flat(sd_b)).norm().item()


def pair_cosine(sd_a, sd_b) -> float:
    a, b = _flat(sd_a), _flat(sd_b)
    return (a @ b / (a.norm() * b.norm())).item()


def _unflatten_like(v, sd_ref):
    out, i = {}, 0
    for k, t in sd_ref.items():
        if torch.is_floating_point(t):
            n = t.numel()
            out[k] = v[i : i + n].view(t.shape).to(t.dtype)
            i += n
        else:
            out[k] = t.clone()
    return out


def duplicate_parent_sham(sd):
    """Control: 'merge' a parent with itself."""
    return interpolate(sd, sd, 0.5)
