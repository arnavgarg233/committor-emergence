"""Deterministic symbolic item--label episodes for ICL acquisition."""

import hashlib
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ICLData:
    """Training episodes plus fixed held-out ICL and memorization probes."""

    train_x: torch.Tensor
    train_y: torch.Tensor
    icl_x: torch.Tensor
    icl_y: torch.Tensor
    memo_x: torch.Tensor
    memo_y: torch.Tensor

    def to(self, device: str) -> "ICLData":
        return ICLData(
            *(
                tensor.to(device)
                for tensor in (
                    self.train_x,
                    self.train_y,
                    self.icl_x,
                    self.icl_y,
                    self.memo_x,
                    self.memo_y,
                )
            )
        )


def _component_seed(cfg, component: str) -> int:
    identity = f"icl|{component}|split={cfg.split_seed}|keys={cfg.n_keys}|values={cfg.n_values}"
    # torch.Generator.manual_seed accepts signed 64-bit values. Staying in the
    # positive 63-bit range also makes saved seed metadata portable.
    return int.from_bytes(hashlib.sha256(identity.encode()).digest()[:8], "big") >> 1


def _unique_balanced_mappings(cfg, count, component, forbidden=()):
    per_value = cfg.n_keys // cfg.n_values
    base = torch.arange(cfg.n_values, dtype=torch.long).repeat_interleave(per_value)
    generator = torch.Generator().manual_seed(_component_seed(cfg, component))
    seen = {tuple(row.tolist()) if torch.is_tensor(row) else tuple(row) for row in forbidden}
    rows = []
    max_attempts = max(10_000, count * 100)
    for _ in range(max_attempts):
        row = base[torch.randperm(cfg.n_keys, generator=generator)]
        key = tuple(row.tolist())
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
        if len(rows) == count:
            return torch.stack(rows)
    raise RuntimeError(
        f"could not construct {count} unique balanced mappings for "
        f"component {component!r} after {max_attempts} attempts"
    )


def build_mapping_banks(cfg):
    """Return nested training mappings and a fixed disjoint evaluation bank."""
    cfg.validate()
    evaluation = _unique_balanced_mappings(cfg, cfg.n_eval_mappings, "evaluation_mappings")
    training = _unique_balanced_mappings(
        cfg, cfg.n_train_mappings, "training_mappings", forbidden=evaluation
    )
    return training, evaluation


def _other_keys(cfg, query_key, generator, count):
    keys = torch.arange(cfg.n_keys, dtype=torch.long)
    pool = keys[keys != query_key]
    return pool[torch.randperm(len(pool), generator=generator)[:count]]


def _episodes(cfg, mappings, episodes_per_mapping, component, *, support_query):
    generator = torch.Generator().manual_seed(_component_seed(cfg, component))
    examples = []
    targets = []
    query_marker = cfg.n_values
    for mapping_index, mapping in enumerate(mappings):
        # offset the key cycle per mapping (no RNG use)
        key_offset = mapping_index % cfg.n_keys
        for episode_index in range(episodes_per_mapping):
            query_key = (episode_index + key_offset) % cfg.n_keys
            if support_query:
                context_keys = torch.cat(
                    (
                        torch.tensor([query_key], dtype=torch.long),
                        _other_keys(cfg, query_key, generator, cfg.n_examples - 1),
                    )
                )
                order = torch.randperm(cfg.n_examples, generator=generator)
                context_keys = context_keys[order]
            else:
                context_keys = _other_keys(cfg, query_key, generator, cfg.n_examples)
            context_values = mapping[context_keys]
            context = torch.stack((context_keys, context_values), dim=-1)
            query = torch.tensor([[query_key, query_marker]], dtype=torch.long)
            examples.append(torch.cat((context, query), dim=0))
            targets.append(mapping[query_key])
    return torch.stack(examples), torch.stack(targets)


def build_icl_data(cfg) -> ICLData:
    """Build the fixed data used by every sibling for this configuration."""
    cfg.validate()
    training_mappings, evaluation_mappings = build_mapping_banks(cfg)
    train_x, train_y = _episodes(
        cfg, training_mappings, cfg.episodes_per_mapping, "training_episodes", support_query=True
    )
    icl_x, icl_y = _episodes(
        cfg,
        evaluation_mappings,
        cfg.eval_episodes_per_mapping,
        "icl_probe_episodes",
        support_query=True,
    )
    memo_x, memo_y = _episodes(
        cfg,
        training_mappings,
        cfg.eval_episodes_per_mapping,
        "memorization_probe_episodes",
        support_query=False,
    )
    return ICLData(train_x, train_y, icl_x, icl_y, memo_x, memo_y)
