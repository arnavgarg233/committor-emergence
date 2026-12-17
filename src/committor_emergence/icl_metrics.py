"""Scalar observables of in-context learning checkpoints."""

import math
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .icl_model import ICLTransformer
from .icl_task import build_icl_data

PANEL_VERSION = "icl-panel-foundational"
PANEL_BLOCKS = (
    "global",
    "embed",
    "value_embed",
    "pos",
    "attn",
    "mlp",
    "ln",
    "unembed",
)
_COARSE_BLOCKS = PANEL_BLOCKS[1:]

_SCALAR_NAMES = (
    "icl_accuracy",
    "memorization_accuracy",
    "icl_cross_entropy",
    "memorization_cross_entropy",
    "icl_query_margin",
    "memorization_query_margin",
    "train_loss",
    "train_accuracy",
    "query_attention_matching_support_mass",
    "query_attention_entropy",
    "query_attention_matching_support_mass_head_max",
    "query_attention_matching_support_mass_head_mean",
)
_NORM_NAMES = tuple(
    f"{prefix}_{block}"
    for prefix in (
        "param_norm",
        "displacement_norm",
        "adam_exp_avg_norm",
        "adam_exp_avg_sq_norm",
        "probe_grad_norm",
    )
    for block in PANEL_BLOCKS
)
PANEL_METRIC_NAMES = _SCALAR_NAMES + _NORM_NAMES


@contextmanager
def _preserve_rng():
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state_all(cuda_state)


def _checkpoint_dict(checkpoint):
    if isinstance(checkpoint, (str, Path)):
        return torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError("checkpoint must be a path or captured state dict")
    return checkpoint


def _cloned_model_state(checkpoint):
    try:
        source = checkpoint["model"]
    except (KeyError, TypeError) as error:
        raise ValueError("checkpoint is missing captured model state") from error
    return {
        name: value.detach().clone() if torch.is_tensor(value) else value
        for name, value in source.items()
    }


def _temporary_model(cfg, checkpoint):
    state = _cloned_model_state(checkpoint)
    with _preserve_rng():
        model = ICLTransformer(cfg)
    model.load_state_dict(state, strict=True)
    return model.to(cfg.device)


def _initial_model(cfg, init_seed):
    with _preserve_rng():
        torch.manual_seed(int(init_seed))
        model = ICLTransformer(cfg)
    return model.to(cfg.device)


def _block_for_parameter(name):
    if name == "pos":
        return "pos"
    if name.startswith("key_embed."):
        return "embed"
    if name.startswith("value_embed."):
        return "value_embed"
    if name.startswith("attn."):
        return "attn"
    if name.startswith("mlp."):
        return "mlp"
    if name.startswith("ln1.") or name.startswith("ln2."):
        return "ln"
    if name.startswith("unembed."):
        return "unembed"
    raise ValueError(f"unmapped ICL parameter {name!r}")


def _group_values(named_values):
    groups = {block: [] for block in PANEL_BLOCKS}
    for name, value in named_values:
        groups["global"].append(value)
        groups[_block_for_parameter(name)].append(value)
    return groups


def _tensor_norm(values):
    if not values:
        return 0.0
    total = torch.zeros((), device=values[0].device, dtype=torch.float32)
    for value in values:
        detached = value.detach()
        total = total + (detached.float() * detached.float()).sum()
    return float(total.sqrt().item())


def _group_norms(named_values, prefix):
    groups = _group_values(named_values)
    return {f"{prefix}_{block}": _tensor_norm(groups[block]) for block in PANEL_BLOCKS}


def _classification_stats(model, x, y, batch_size):
    total_loss = 0.0
    total_correct = 0
    total_margin = 0.0
    total = len(x)
    with torch.no_grad():
        for start in range(0, total, batch_size):
            logits = model(x[start : start + batch_size])
            targets = y[start : start + batch_size]
            total_loss += float(F.cross_entropy(logits, targets, reduction="sum").item())
            total_correct += int((logits.argmax(dim=-1) == targets).sum())
            target_logits = logits.gather(1, targets[:, None]).squeeze(1)
            competitor_logits = logits.masked_fill(
                F.one_hot(targets, logits.shape[-1]).bool(),
                float("-inf"),
            ).amax(dim=-1)
            total_margin += float((target_logits - competitor_logits).sum())
    if total <= 0:
        raise ValueError("metric bank must contain at least one episode")
    return {
        "accuracy": total_correct / total,
        "cross_entropy": total_loss / total,
        "query_margin": total_margin / total,
    }


def _attention_stats(model, x, batch_size):
    total_examples = len(x)
    if total_examples <= 0:
        raise ValueError("attention probe bank must contain one episode")
    mass_sum = 0.0
    entropy_sum = 0.0
    head_max_sum = 0.0
    head_mean_sum = 0.0
    with torch.no_grad():
        for start in range(0, total_examples, batch_size):
            batch = x[start : start + batch_size]
            key_onehot = F.one_hot(batch[..., 0], model.key_embed.num_embeddings).to(
                model.key_embed.weight.dtype
            )
            value_onehot = F.one_hot(batch[..., 1], model.value_embed.num_embeddings).to(
                model.value_embed.weight.dtype
            )
            hidden = key_onehot @ model.key_embed.weight
            hidden = hidden + value_onehot @ model.value_embed.weight
            hidden = hidden + model.pos
            normalized = model.ln1(hidden)
            _attended, weights = model.attn(
                normalized,
                normalized,
                normalized,
                attn_mask=model.mask,
                need_weights=True,
                average_attn_weights=False,
            )
            query_weights = weights[:, :, -1, :]
            support_keys = batch[:, :-1, 0]
            query_keys = batch[:, -1, 0]
            matching = support_keys == query_keys[:, None]
            matching = torch.cat(
                (
                    matching,
                    torch.zeros((len(batch), 1), dtype=torch.bool, device=batch.device),
                ),
                dim=1,
            )
            matching_mass = (query_weights * matching[:, None, :].to(query_weights.dtype)).sum(
                dim=-1
            )
            entropy = -(query_weights * query_weights.clamp_min(1e-12).log()).sum(dim=-1)
            mass_sum += float(matching_mass.sum().item())
            entropy_sum += float(entropy.sum().item())
            head_max_sum += float(matching_mass.amax(dim=1).sum().item())
            head_mean_sum += float(matching_mass.mean(dim=1).sum().item())
    return {
        "query_attention_matching_support_mass": mass_sum / (total_examples * weights.shape[1]),
        "query_attention_entropy": entropy_sum / (total_examples * weights.shape[1]),
        "query_attention_matching_support_mass_head_max": head_max_sum / total_examples,
        "query_attention_matching_support_mass_head_mean": head_mean_sum / total_examples,
    }


def _probe_grad_norms(model, x, y, batch_size):
    named_parameters = list(model.named_parameters())
    parameters = [parameter for _name, parameter in named_parameters]
    accumulators = {name: torch.zeros_like(parameter) for name, parameter in named_parameters}
    total = len(x)
    if total <= 0:
        raise ValueError("gradient probe bank must contain one episode")
    model.zero_grad(set_to_none=True)
    for start in range(0, total, batch_size):
        logits = model(x[start : start + batch_size])
        loss = F.cross_entropy(logits, y[start : start + batch_size], reduction="sum")
        gradients = torch.autograd.grad(loss, parameters, allow_unused=True)
        for (name, _parameter), gradient in zip(named_parameters, gradients):
            if gradient is not None:
                accumulators[name].add_(gradient.detach())
    named_means = [(name, value / total) for name, value in accumulators.items()]
    return _group_norms(named_means, "probe_grad_norm")


def _moment_named_values(checkpoint, model):
    optimizer = checkpoint.get("opt")
    if not isinstance(optimizer, dict):
        raise ValueError("checkpoint is missing captured optimizer state")
    groups = optimizer.get("param_groups", [])
    parameter_ids = [parameter_id for group in groups for parameter_id in group.get("params", [])]
    named_parameters = list(model.named_parameters())
    if len(parameter_ids) != len(named_parameters):
        raise ValueError("checkpoint optimizer parameter order does not match model")
    states = optimizer.get("state", {})
    avg_values = []
    square_values = []
    for (name, parameter), parameter_id in zip(named_parameters, parameter_ids):
        state = states.get(parameter_id, {})
        avg = state.get("exp_avg")
        square = state.get("exp_avg_sq")
        if avg is None:
            avg = torch.zeros_like(parameter)
        if square is None:
            square = torch.zeros_like(parameter)
        avg_values.append((name, avg.to(parameter.device)))
        square_values.append((name, square.to(parameter.device)))
    return avg_values, square_values


def _panel_from_model(cfg, model, initial, checkpoint, data):
    model.eval()
    initial.eval()
    train_stats = _classification_stats(model, data.train_x, data.train_y, cfg.eval_batch_size)
    icl_stats = _classification_stats(model, data.icl_x, data.icl_y, cfg.eval_batch_size)
    memo_stats = _classification_stats(model, data.memo_x, data.memo_y, cfg.eval_batch_size)
    panel = {
        "icl_accuracy": icl_stats["accuracy"],
        "memorization_accuracy": memo_stats["accuracy"],
        "icl_cross_entropy": icl_stats["cross_entropy"],
        "memorization_cross_entropy": memo_stats["cross_entropy"],
        "icl_query_margin": icl_stats["query_margin"],
        "memorization_query_margin": memo_stats["query_margin"],
        "train_loss": train_stats["cross_entropy"],
        "train_accuracy": train_stats["accuracy"],
    }
    panel.update(_group_norms(list(model.named_parameters()), "param_norm"))
    panel.update(
        _group_norms(
            [
                (name, parameter - dict(initial.named_parameters())[name])
                for name, parameter in model.named_parameters()
            ],
            "displacement_norm",
        )
    )
    avg_values, square_values = _moment_named_values(checkpoint, model)
    panel.update(_group_norms(avg_values, "adam_exp_avg_norm"))
    panel.update(_group_norms(square_values, "adam_exp_avg_sq_norm"))
    panel.update(_attention_stats(model, data.icl_x, cfg.eval_batch_size))
    panel.update(_probe_grad_norms(model, data.icl_x, data.icl_y, cfg.eval_batch_size))
    return panel


def extract_panel(cfg, checkpoint, init_seed, *, data=None):
    """Scalar observables of one checkpoint (the checkpoint is not modified)."""
    cfg.validate()
    checkpoint = _checkpoint_dict(checkpoint)
    with _preserve_rng():
        model = _temporary_model(cfg, checkpoint)
        initial = _initial_model(cfg, init_seed)
        if data is None:
            data = build_icl_data(cfg)
        data = data.to(cfg.device)
        panel = _panel_from_model(cfg, model, initial, checkpoint, data)
    missing = set(PANEL_METRIC_NAMES) - set(panel)
    extra = set(panel) - set(PANEL_METRIC_NAMES)
    if missing or extra:
        raise RuntimeError(
            f"panel schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    ordered = {name: float(panel[name]) for name in PANEL_METRIC_NAMES}
    nonfinite = [name for name, value in ordered.items() if not math.isfinite(value)]
    if nonfinite:
        raise FloatingPointError(f"non-finite panel values: {nonfinite}")
    return ordered


# Comparator signals computed from a single checkpoint:
#
#   ildr_inter_intra / ildr_fisher_trace
#       Inter/intra-class distance ratio on penultimate (pre-unembed)
#       representations (arXiv:2604.20923).  Larger => classes are more
#       separated in feature space, the paper's grokking/ICL predictor.
#   commutator_defect / commutator_defect_normalized
#       Non-commutativity of two successive gradient updates
#       (arXiv:2602.16967).  Two SGD steps on disjoint probe batches A,B
#       commute to O(eta); the leading defect is eta^2 (H_A g_B - H_B g_A).
#       We report ||H_A g_B - H_B g_A|| via exact Hessian-vector products
#       (no optimizer step is ever taken -> non-mutating).
#   wang_spectral_entropy / wang_spectral_residual
#       Documented cheap single-checkpoint proxy for the Wang distributional-
#       spectral / Hankel-DMD diagnostic (arXiv:2605.08237).  Full Hankel-DMD
#       needs a trajectory; from one checkpoint we instead read the
#       singular-value spectrum of the centered penultimate representation
#       matrix: normalized spectral entropy and the top-mode spectral
#       residual (1 - leading energy fraction).
#   hessian_top_eig
#       Loss-landscape curvature = top Hessian eigenvalue of the ICL loss via
#       deterministic power iteration on Hessian-vector products
#       (arXiv:2306.13253).
# Double backward (commutator, Hessian) uses the math SDPA backend.

COMPETITOR_VERSION = "icl-competitors-foundational"
COMPETITOR_METRIC_NAMES = (
    "ildr_inter_intra",
    "ildr_fisher_trace",
    "commutator_defect",
    "commutator_defect_normalized",
    "wang_spectral_entropy",
    "wang_spectral_residual",
    "hessian_top_eig",
)
_HESSIAN_POWER_ITERS = 12
_HESSIAN_INIT_SEED = 20260715


def _penultimate_representations(model, x, batch_size):
    reps = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = x[start : start + batch_size]
            key_onehot = F.one_hot(batch[..., 0], model.key_embed.num_embeddings).to(
                model.key_embed.weight.dtype
            )
            value_onehot = F.one_hot(batch[..., 1], model.value_embed.num_embeddings).to(
                model.value_embed.weight.dtype
            )
            hidden = key_onehot @ model.key_embed.weight
            hidden = hidden + value_onehot @ model.value_embed.weight
            hidden = hidden + model.pos
            normalized = model.ln1(hidden)
            attended, _ = model.attn(
                normalized, normalized, normalized, attn_mask=model.mask, need_weights=False
            )
            hidden = hidden + attended
            hidden = hidden + model.mlp(model.ln2(hidden))
            reps.append(hidden[:, -1, :].detach())
    return torch.cat(reps, dim=0)


def _ildr_scalars(reps, labels):
    z = reps.double().cpu()
    y = labels.cpu()
    classes = torch.unique(y)
    grand_mean = z.mean(dim=0)
    centroids = []
    intra_dist_sum = 0.0
    within_scatter = 0.0
    between_scatter = 0.0
    total = len(z)
    for cls in classes:
        members = z[y == cls]
        centroid = members.mean(dim=0)
        centroids.append(centroid)
        deltas = members - centroid
        intra_dist_sum += float(deltas.norm(dim=1).sum())
        within_scatter += float((deltas * deltas).sum())
        between_scatter += float(len(members) * ((centroid - grand_mean) ** 2).sum())
    intra_dist_mean = intra_dist_sum / max(total, 1)
    centroids = torch.stack(centroids)
    pair_sum = 0.0
    pair_count = 0
    for i in range(len(centroids)):
        for j in range(i + 1, len(centroids)):
            pair_sum += float((centroids[i] - centroids[j]).norm())
            pair_count += 1
    inter_dist_mean = pair_sum / max(pair_count, 1)
    within_scatter /= max(total, 1)
    between_scatter /= max(total, 1)
    return {
        "ildr_inter_intra": inter_dist_mean / (intra_dist_mean + 1e-12),
        "ildr_fisher_trace": between_scatter / (within_scatter + 1e-12),
    }


def _wang_spectral_scalars(reps):
    z = reps.double().cpu()
    centered = z - z.mean(dim=0)
    singular = torch.linalg.svdvals(centered)
    energy = singular**2
    total = float(energy.sum())
    if total <= 0.0:
        return {"wang_spectral_entropy": 0.0, "wang_spectral_residual": 0.0}
    probs = energy / total
    support = probs.numel()
    entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum())
    normalizer = math.log(support) if support > 1 else 1.0
    return {
        "wang_spectral_entropy": entropy / normalizer,
        "wang_spectral_residual": float(1.0 - probs[0]),
    }


def _grad_vector(model, params, x, y, *, create_graph):
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    return torch.autograd.grad(loss, params, create_graph=create_graph)


def _flat_norm(vectors):
    return math.sqrt(sum(float((v * v).sum()) for v in vectors))


def _commutator_scalars(model, x, y):
    params = [p for p in model.parameters() if p.requires_grad]
    half = len(x) // 2
    if half == 0:
        raise ValueError("commutator probe needs at least two episodes")
    x_a, y_a = x[:half], y[:half]
    x_b, y_b = x[half:], y[half:]
    grad_a = _grad_vector(model, params, x_a, y_a, create_graph=True)
    grad_b_detached = [
        g.detach() for g in _grad_vector(model, params, x_b, y_b, create_graph=False)
    ]
    dot_ab = sum((a * b).sum() for a, b in zip(grad_a, grad_b_detached))
    hess_a_grad_b = torch.autograd.grad(dot_ab, params)
    grad_b = _grad_vector(model, params, x_b, y_b, create_graph=True)
    grad_a_detached = [
        g.detach() for g in _grad_vector(model, params, x_a, y_a, create_graph=False)
    ]
    dot_ba = sum((b * a).sum() for b, a in zip(grad_b, grad_a_detached))
    hess_b_grad_a = torch.autograd.grad(dot_ba, params)
    commutator = [ab - ba for ab, ba in zip(hess_a_grad_b, hess_b_grad_a)]
    defect = _flat_norm(commutator)
    scale = _flat_norm(grad_a_detached) * _flat_norm(grad_b_detached)
    return {
        "commutator_defect": defect,
        "commutator_defect_normalized": defect / (scale + 1e-12),
    }


def _hessian_top_eig(model, x, y):
    params = [p for p in model.parameters() if p.requires_grad]

    def hessian_vector_product(vector):
        grad = _grad_vector(model, params, x, y, create_graph=True)
        dot = sum((g * v).sum() for g, v in zip(grad, vector))
        return torch.autograd.grad(dot, params)

    with _preserve_rng():
        torch.manual_seed(_HESSIAN_INIT_SEED)
        vector = [torch.randn_like(p) for p in params]
    norm = _flat_norm(vector)
    vector = [v / norm for v in vector]
    eigenvalue = 0.0
    for _ in range(_HESSIAN_POWER_ITERS):
        product = hessian_vector_product(vector)
        eigenvalue = sum(float((h * v).sum()) for h, v in zip(product, vector))
        norm = _flat_norm(product)
        if norm == 0.0:
            break
        vector = [h / norm for h in product]
    return {"hessian_top_eig": eigenvalue}


def extract_competitor_signals(cfg, checkpoint, init_seed=None, *, data=None):
    """Extract the 2026-competitor scalar signals without mutating inputs."""
    cfg.validate()
    checkpoint = _checkpoint_dict(checkpoint)
    signals = {}
    with _preserve_rng():
        with sdpa_kernel(SDPBackend.MATH):
            model = _temporary_model(cfg, checkpoint)
            model.eval()
            if data is None:
                data = build_icl_data(cfg)
            data = data.to(cfg.device)
            reps = _penultimate_representations(model, data.icl_x, cfg.eval_batch_size)
            signals.update(_ildr_scalars(reps, data.icl_y))
            signals.update(_wang_spectral_scalars(reps))
            signals.update(_commutator_scalars(model, data.icl_x, data.icl_y))
            signals.update(_hessian_top_eig(model, data.icl_x, data.icl_y))
    missing = set(COMPETITOR_METRIC_NAMES) - set(signals)
    extra = set(signals) - set(COMPETITOR_METRIC_NAMES)
    if missing or extra:
        raise RuntimeError(
            f"competitor schema mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    ordered = {name: float(signals[name]) for name in COMPETITOR_METRIC_NAMES}
    nonfinite = [name for name, value in ordered.items() if not math.isfinite(value)]
    if nonfinite:
        raise FloatingPointError(f"non-finite competitor values: {nonfinite}")
    return ordered
