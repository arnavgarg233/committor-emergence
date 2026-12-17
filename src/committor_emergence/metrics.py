"""Progress measures for modular addition."""

import math

import torch
import torch.nn.functional as F

from .model import build_model


def _build_model(cfg, model_sd):
    model = build_model(cfg).to(cfg.device)
    model.load_state_dict(model_sd)
    model.eval()
    return model


def weight_norms(model_sd):
    """Global L2 over all floating params and a per-tensor L2 dict."""
    per = {}
    sq = 0.0
    for name, v in model_sd.items():
        if not torch.is_tensor(v) or not v.is_floating_point():
            continue
        n = float(v.detach().float().pow(2).sum())
        per[name] = math.sqrt(n)
        sq += n
    return math.sqrt(sq), per


def _real_dft_basis(p, device):
    x = torch.arange(p, device=device, dtype=torch.float64)
    K = (p - 1) // 2
    k = torch.arange(1, K + 1, device=device, dtype=torch.float64).unsqueeze(1)
    ang = 2.0 * math.pi * k * x.unsqueeze(0) / p  # (K, p)
    u0 = torch.full((p,), 1.0 / math.sqrt(p), device=device, dtype=torch.float64)
    cos = math.sqrt(2.0 / p) * torch.cos(ang)
    sin = math.sqrt(2.0 / p) * torch.sin(ang)
    return u0, cos, sin


def embedding_fourier(embed_number, p, n_key=5):
    """Nanda-style embedding Fourier structure."""
    E = embed_number.detach().to(torch.float64)
    dev = E.device
    u0, cos, sin = _real_dft_basis(p, dev)
    const_energy = float((u0 @ E).pow(2).sum())
    ce = (cos @ E).pow(2).sum(dim=1)  # (K,) cos energy
    se = (sin @ E).pow(2).sum(dim=1)  # (K,) sin energy
    freq_energy = ce + se  # (K,) per non-const freq
    total = const_energy + float(freq_energy.sum())
    nc_total = float(freq_energy.sum())
    frac = freq_energy / (total + 1e-30)  # of TOTAL incl const

    K = freq_energy.numel()
    nk = min(n_key, K)
    top_e, top_i = torch.topk(freq_energy, nk)
    key_freqs = [int(i) + 1 for i in top_i.tolist()]  # frequency index k>=1
    top5 = min(5, K)
    top5_e = torch.topk(freq_energy, top5).values.sum()
    conc_top5 = float(top5_e / (total + 1e-30))  # frac of TOTAL energy
    #   (== sum of the top-5 freq_energy_frac entries; consistent with them)

    pk = freq_energy / (nc_total + 1e-30)  # normalized over freqs
    ipr = float(pk.pow(2).sum())  # inverse participation ratio
    eff_nfreq = 1.0 / (ipr + 1e-30)  # effective # of freqs (~1 if single)

    return {
        "const_frac": const_energy / (total + 1e-30),
        "freq_energy_frac": frac.tolist(),  # length K, of total energy
        "key_freqs": key_freqs,
        "key_freq_energy_frac": (top_e / (total + 1e-30)).tolist(),
        "conc_top5": conc_top5,
        "ipr": ipr,
        "eff_nfreq": eff_nfreq,
    }


def mlp_first_layer_fourier(first_weight, p, n_key=5):
    """Fourier structure of modadd operand weights in an MLP first layer."""
    expected_inputs = 3 * (p + 1)
    if first_weight.ndim != 2 or first_weight.shape[1] != expected_inputs:
        raise ValueError(
            "mlp2 modadd first-layer weight must have shape "
            f"(hidden, {expected_inputs}); got {tuple(first_weight.shape)}"
        )
    vocab_size = p + 1
    first_operand = first_weight[:, :p].T
    second_operand = first_weight[:, vocab_size : vocab_size + p].T
    number_features = torch.cat((first_operand, second_operand), dim=1)
    return embedding_fourier(number_features, p, n_key=n_key)


@torch.no_grad()
def _full_grid_logits(cfg, model):
    p = cfg.p
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    eq = torch.full_like(a, p)
    x = torch.stack([a, b, eq], dim=1).to(cfg.device)  # (p^2, 3)
    logits = model(x)  # (p^2, p)
    return logits.reshape(p, p, p)


def _key_mask(p, key_freqs, device):
    j = torch.arange(p, device=device)
    fmag = torch.minimum(j, p - j)  # folded frequency magnitude
    kset = torch.zeros(p, dtype=torch.bool, device=device)
    kset[0] = True
    for k in key_freqs:
        kset |= fmag == int(k)
    m = kset.unsqueeze(1) & kset.unsqueeze(0)  # (p, p)
    return m.to(torch.float64).unsqueeze(-1)  # (p, p, 1)


def restricted_excluded_loss(logits3d, y_all, key_freqs, p, train_mask):
    """Restricted / excluded logit-spectrum loss (see module docstring)."""
    L = logits3d.to(torch.float64)
    Lhat = torch.fft.fft2(L, dim=(0, 1))
    M = _key_mask(p, key_freqs, L.device)
    restr = torch.fft.ifft2(Lhat * M, dim=(0, 1)).real
    excl = torch.fft.ifft2(Lhat * (1.0 - M), dim=(0, 1)).real

    def ce(z, sub):
        zf = z.reshape(p * p, p)
        if sub is not None:
            zf, yy = zf[sub], y_all[sub]
        else:
            yy = y_all
        return float(F.cross_entropy(zf.float(), yy))

    return {
        "restricted_loss": ce(restr, train_mask),
        "excluded_loss": ce(excl, train_mask),
        "full_loss": ce(L, train_mask),
        "restricted_loss_all": ce(restr, None),
        "excluded_loss_all": ce(excl, None),
        "full_loss_all": ce(L, None),
    }


def compute_all(cfg, model_sd, data, n_key=5):
    """Flat, JSON-serializable dict of every progress measure for one state."""
    model = _build_model(cfg, model_sd)
    p = cfg.p
    out = {}

    gnorm, per = weight_norms(model_sd)
    out["weight_norm_global"] = gnorm
    for name, v in per.items():
        out["wnorm/" + name] = v

    if getattr(cfg, "arch", "transformer") == "transformer":
        embed_number = model.embed.weight[:p]
        four = embedding_fourier(embed_number, p, n_key=n_key)
        out["embed_const_frac"] = four["const_frac"]
        out["embed_freq_energy_frac"] = four["freq_energy_frac"]
        out["embed_key_freqs"] = four["key_freqs"]
        out["embed_key_freq_energy_frac"] = four["key_freq_energy_frac"]
        out["embed_conc_top5"] = four["conc_top5"]
        out["embed_ipr"] = four["ipr"]
        out["embed_eff_nfreq"] = four["eff_nfreq"]
    else:
        four = mlp_first_layer_fourier(model.fc1.weight, p, n_key=n_key)
        out["mlp_first_const_frac"] = four["const_frac"]
        out["mlp_first_freq_energy_frac"] = four["freq_energy_frac"]
        out["mlp_first_key_freqs"] = four["key_freqs"]
        out["mlp_first_key_freq_energy_frac"] = four["key_freq_energy_frac"]
        out["mlp_first_conc_top5"] = four["conc_top5"]
        out["mlp_first_ipr"] = four["ipr"]
        out["mlp_first_eff_nfreq"] = four["eff_nfreq"]

    logits3d = _full_grid_logits(cfg, model)
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    y_all = ((a + b) % p).to(cfg.device)  # grid index = a*p+b
    tr_x = data[0]
    train_idx = (tr_x[:, 0].to("cpu") * p + tr_x[:, 1].to("cpu")).to(cfg.device)
    train_mask = train_idx.long()

    rl = restricted_excluded_loss(logits3d, y_all, four["key_freqs"], p, train_mask)
    out.update(rl)

    return _jsonable(out)


def _jsonable(d):
    clean = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            v = v.item() if v.ndim == 0 else v.tolist()
        elif isinstance(v, (list, tuple)):
            v = [
                float(x) if isinstance(x, float) else (x.item() if torch.is_tensor(x) else x)
                for x in v
            ]
        clean[str(k)] = v
    return clean


# Comparator signals for modular addition (same definitions as icl_metrics).
from . import icl_metrics as _cm  # noqa: E402

MODADD_COMPETITOR_VERSION = "modadd-competitors-foundational"
MODADD_COMPETITOR_METRIC_NAMES = _cm.COMPETITOR_METRIC_NAMES


def _modadd_penultimate(model, x, batch_size=4096):
    reps = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = x[start : start + batch_size]
            onehot = F.one_hot(batch, model.embed.num_embeddings).to(model.embed.weight.dtype)
            hidden = onehot @ model.embed.weight + model.pos
            normalized = model.ln1(hidden)
            attended, _ = model.attn(
                normalized, normalized, normalized, attn_mask=model.mask, need_weights=False
            )
            hidden = hidden + attended
            hidden = hidden + model.mlp(model.ln2(hidden))
            reps.append(hidden[:, -1, :].detach())
    return torch.cat(reps, dim=0)


def competitor_signals(cfg, model_sd, data, *, batch_size=4096):
    """2026-competitor scalar signals for a modadd transformer checkpoint."""
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if getattr(cfg, "arch", "transformer") != "transformer":
        raise ValueError("modadd competitor signals require the transformer arch")
    train_x, train_y = data[0], data[1]
    signals = {}
    with _cm._preserve_rng():
        with sdpa_kernel(SDPBackend.MATH):
            model = _build_model(cfg, model_sd)
            reps = _modadd_penultimate(model, train_x, batch_size)
            signals.update(_cm._ildr_scalars(reps, train_y))
            signals.update(_cm._wang_spectral_scalars(reps))
            signals.update(_cm._commutator_scalars(model, train_x, train_y))
            signals.update(_cm._hessian_top_eig(model, train_x, train_y))
    missing = set(MODADD_COMPETITOR_METRIC_NAMES) - set(signals)
    if missing:
        raise RuntimeError(f"modadd competitor schema missing: {sorted(missing)}")
    ordered = {name: float(signals[name]) for name in MODADD_COMPETITOR_METRIC_NAMES}
    nonfinite = [name for name, value in ordered.items() if not math.isfinite(value)]
    if nonfinite:
        raise FloatingPointError(f"non-finite modadd competitor: {nonfinite}")
    return ordered
