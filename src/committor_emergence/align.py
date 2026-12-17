"""Permutation alignment of independently initialized parents."""

import torch

from . import merge as mergelib


def _hungarian(cost):
    n = len(cost)
    INF = float("inf")
    u = [0.0] * (n + 1)
    v = [0.0] * (n + 1)
    p = [0] * (n + 1)  # p[j] = row currently matched to column j
    way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [INF] * (n + 1)
        used = [False] * (n + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = -1
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    ans = [0] * n
    for j in range(1, n + 1):
        ans[p[j] - 1] = j - 1
    return ans


def _match(feat_b, feat_a):
    cost = (-(feat_b @ feat_a.t())).tolist()  # minimize -<B_i, A_j>
    ans = _hungarian(cost)  # ans[i] = A-slot for B-unit i
    n = len(ans)
    P = [0] * n
    for i, j in enumerate(ans):  # B-unit i -> A-slot j
        P[j] = i  # new slot j holds old unit i
    return torch.tensor(P, dtype=torch.long)


def _mlp_features(sd):
    w_in = sd["mlp.0.weight"]  # (d_mlp, d)
    b_in = sd["mlp.0.bias"].unsqueeze(1)  # (d_mlp, 1)
    w_out = sd["mlp.2.weight"].t()  # (d_mlp, d) after transpose
    return torch.cat([w_in, b_in, w_out], dim=1)


def _head_features(sd, n_heads):
    d = sd["attn.out_proj.weight"].shape[0]
    hd = d // n_heads
    W = sd["attn.in_proj_weight"]  # (3d, d), blocks q|k|v
    b = sd["attn.in_proj_bias"]  # (3d,)
    Wo = sd["attn.out_proj.weight"]  # (d, d), cols are head-concat
    feats = []
    for h in range(n_heads):
        parts = []
        for blk in range(3):  # q, k, v
            r0 = blk * d + h * hd
            parts.append(W[r0 : r0 + hd, :].reshape(-1))
            parts.append(b[r0 : r0 + hd])
        parts.append(Wo[:, h * hd : (h + 1) * hd].reshape(-1))
        feats.append(torch.cat(parts))
    return torch.stack(feats)  # (n_heads, feat_dim)


def _dmodel_features(sd, n_heads):
    cols = [
        sd["embed.weight"].t(),  # (d, p+1)
        sd["pos"].t(),  # (d, 3)
        sd["attn.in_proj_weight"].t(),  # (d, 3d) input cols
        sd["attn.out_proj.weight"],  # (d, d) output rows
        sd["attn.out_proj.bias"].unsqueeze(1),
        sd["mlp.0.weight"].t(),  # (d, d_mlp) input cols
        sd["mlp.2.weight"],  # (d, d_mlp) output rows
        sd["mlp.2.bias"].unsqueeze(1),
        sd["unembed.weight"].t(),
    ]  # (d, p)
    return torch.cat(cols, dim=1)  # (d, feat_dim)


def _apply_mlp(sd, P):
    sd["mlp.0.weight"] = sd["mlp.0.weight"][P, :]
    sd["mlp.0.bias"] = sd["mlp.0.bias"][P]
    sd["mlp.2.weight"] = sd["mlp.2.weight"][:, P]


def _apply_heads(sd, P, n_heads):
    d = sd["attn.out_proj.weight"].shape[0]
    hd = d // n_heads
    # row index map for one d-sized block, expanded to head_dim rows
    row = torch.cat([torch.arange(int(P[j]) * hd, int(P[j]) * hd + hd) for j in range(n_heads)])
    full_rows = torch.cat([row + blk * d for blk in range(3)])
    sd["attn.in_proj_weight"] = sd["attn.in_proj_weight"][full_rows, :]
    sd["attn.in_proj_bias"] = sd["attn.in_proj_bias"][full_rows]
    sd["attn.out_proj.weight"] = sd["attn.out_proj.weight"][:, row]


def _apply_dmodel(sd, Q):
    sd["embed.weight"] = sd["embed.weight"][:, Q]
    sd["pos"] = sd["pos"][:, Q]
    sd["attn.in_proj_weight"] = sd["attn.in_proj_weight"][:, Q]
    sd["attn.out_proj.weight"] = sd["attn.out_proj.weight"][Q, :]
    sd["attn.out_proj.bias"] = sd["attn.out_proj.bias"][Q]
    sd["mlp.0.weight"] = sd["mlp.0.weight"][:, Q]
    sd["mlp.2.weight"] = sd["mlp.2.weight"][Q, :]
    sd["mlp.2.bias"] = sd["mlp.2.bias"][Q]
    sd["unembed.weight"] = sd["unembed.weight"][:, Q]


def align(sd_b, sd_a, mlp=True, heads=True, d_model=False, n_heads=None):
    """Permute sd_b into sd_a's basin, preserving B's function."""
    out = {k: v.clone() for k, v in sd_b.items()}
    if (heads or d_model) and n_heads is None:
        raise ValueError(
            "n_heads is required for head/d_model alignment "
            "(pass cfg.n_heads; it is not in the state_dict)"
        )

    info = {
        "n_heads": n_heads,
        "dist_before": mergelib.pair_distance(sd_b, sd_a),
        "cos_before": mergelib.pair_cosine(sd_b, sd_a),
    }

    if mlp:
        P = _match(_mlp_features(out), _mlp_features(sd_a))
        _apply_mlp(out, P)
        info["perm_mlp"] = P.tolist()
    if heads:
        Ph = _match(_head_features(out, n_heads), _head_features(sd_a, n_heads))
        _apply_heads(out, Ph, n_heads)
        info["perm_heads"] = Ph.tolist()
    if d_model:
        Q = _match(_dmodel_features(out, n_heads), _dmodel_features(sd_a, n_heads))
        _apply_dmodel(out, Q)
        info["perm_dmodel"] = Q.tolist()

    info["dist_after"] = mergelib.pair_distance(out, sd_a)
    info["cos_after"] = mergelib.pair_cosine(out, sd_a)
    return out, info
