"""Complete training-state serialization."""

import copy

import torch


def capture(model, opt, sampler, step) -> dict:
    return {
        "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
        # deep copy: state_dict() shares the moment tensors AdamW updates in place
        "opt": copy.deepcopy(opt.state_dict()),
        "sampler": sampler.get_state(),
        "step": step,
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
    }


def restore(state: dict, model, opt, sampler) -> int:
    model.load_state_dict(state["model"])
    # deep copy so branches restored from one in-memory checkpoint do not share tensors
    opt.load_state_dict(copy.deepcopy(state["opt"]))
    sampler.set_state(state["sampler"])
    torch.set_rng_state(
        state["torch_rng"].cpu() if state["torch_rng"].device.type != "cpu" else state["torch_rng"]
    )
    if state["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])
    return state["step"]


def save(state: dict, path):
    tmp = str(path) + ".tmp"
    torch.save(state, tmp)
    import os

    os.replace(tmp, path)


def load(path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


def reset_optimizer(model, cfg):
    """Reset protocol: fresh AdamW moments."""
    return torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=tuple(cfg.betas), weight_decay=cfg.weight_decay
    )
