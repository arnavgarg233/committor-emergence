"""Datasets for modular addition, sparse parity and S5 composition."""

import itertools

import torch

from .seeds import seed_block


def build_dataset(cfg):
    """Return ``(train_x, train_y, test_x, test_y)`` for ``cfg.task``."""
    if cfg.task == "modadd":
        return _build_modadd_dataset(cfg)
    if cfg.task == "parity3":
        return _build_parity_dataset(cfg)
    if cfg.task == "permcomp":
        return _build_group_dataset(cfg)
    raise ValueError(f"unknown task {cfg.task!r}; expected 'modadd', 'parity3', or 'permcomp'")


def chance_accuracy(cfg):
    """Chance classifier accuracy for task-generic eligibility checks."""
    if cfg.task == "modadd":
        return 1.0 / cfg.p
    if cfg.task == "parity3":
        return 0.5
    if cfg.task == "permcomp":
        return 1.0 / cfg.p
    raise ValueError(f"unknown task {cfg.task!r}; expected 'modadd', 'parity3', or 'permcomp'")


def _build_modadd_dataset(cfg):
    p = cfg.p
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    eq = torch.full_like(a, p)  # '=' token has id p
    x = torch.stack([a, b, eq], dim=1)  # (p^2, 3)
    y = (a + b) % p  # (p^2,)

    g = torch.Generator().manual_seed(cfg.split_seed)
    perm = torch.randperm(p * p, generator=g)
    n_train = int(cfg.train_frac * p * p)
    tr, te = perm[:n_train], perm[n_train:]
    return x[tr], y[tr], x[te], y[te]


def _parity_seed(cfg, component, *, include_size):
    ident = f"parity|{component}|split={cfg.split_seed}|n_bits={cfg.n_bits}|k={cfg.k}"
    if include_size:
        ident += f"|dataset_size={cfg.dataset_size}"
    return seed_block("adhoc", ident)


def parity_secret_indices(cfg):
    """Return the fixed secret coordinates for a parity configuration."""
    if not 0 < cfg.k <= cfg.n_bits:
        raise ValueError(
            f"parity k must satisfy 0 < k <= n_bits; got k={cfg.k}, n_bits={cfg.n_bits}"
        )
    g = torch.Generator().manual_seed(_parity_seed(cfg, "secret", include_size=False))
    return torch.randperm(cfg.n_bits, generator=g)[: cfg.k]


def _build_parity_dataset(cfg):
    if cfg.dataset_size < 2:
        raise ValueError("parity dataset_size must be at least 2")
    secret = parity_secret_indices(cfg)
    sample_gen = torch.Generator().manual_seed(_parity_seed(cfg, "samples", include_size=True))
    x = torch.randint(0, 2, (cfg.dataset_size, cfg.n_bits), generator=sample_gen, dtype=torch.long)
    y = x[:, secret].sum(dim=1).remainder(2)

    split_gen = torch.Generator().manual_seed(_parity_seed(cfg, "split", include_size=True))
    perm = torch.randperm(cfg.dataset_size, generator=split_gen)
    n_train = int(cfg.train_frac * cfg.dataset_size)
    if not 0 < n_train < cfg.dataset_size:
        raise ValueError(
            "parity train_frac must produce nonempty train and "
            f"test sets; got train_frac={cfg.train_frac}"
        )
    tr, te = perm[:n_train], perm[n_train:]
    return x[tr], y[tr], x[te], y[te]


# Composition in the symmetric group S_m, with the same input/output format as
# modular addition: cfg.p is the group order m! (S_5 is p = 120) and the split uses
# the same generator over the p * p pairs.
_PERM_TABLE_CACHE = {}
_COMP_TABLE_CACHE = {}


def _degree_from_order(order):
    if order < 1:
        raise ValueError(f"permcomp group order (cfg.p) must be >= 1; got {order}")
    m, fact = 1, 1
    while fact < order:
        m += 1
        fact *= m
    if fact != order:
        raise ValueError(
            f"permcomp requires cfg.p to be a factorial m! (the order of a "
            f"symmetric group S_m); got p={order}. Valid orders: "
            f"2 (S_2), 6 (S_3), 24 (S_4), 120 (S_5), 720 (S_6), ..."
        )
    return m


def _perm_table(m):
    if m not in _PERM_TABLE_CACHE:
        perms = list(itertools.permutations(range(m)))
        _PERM_TABLE_CACHE[m] = torch.tensor(perms, dtype=torch.long)
    return _PERM_TABLE_CACHE[m]


def _composition_table(m):
    if m not in _COMP_TABLE_CACHE:
        perms = _perm_table(m)  # (n, m)
        n = perms.shape[0]
        radix = m ** torch.arange(m)  # (m,)
        # key(perm) = sum_k perm[k] * m**k  in [0, m**m): unique per permutation
        lookup = torch.full((m**m,), -1, dtype=torch.long)
        lookup[(perms * radix).sum(dim=1)] = torch.arange(n)
        left = perms[:, None, :].expand(n, n, m)  # perm_i, over j
        right = perms[None, :, :].expand(n, n, m)  # perm_j, over i
        composed = left.gather(2, right)  # perm_i(perm_j(x))
        table = lookup[(composed * radix).sum(dim=2)]  # (n, n)
        if bool((table < 0).any()):  # closure guard
            raise RuntimeError("permcomp composition escaped the group")
        _COMP_TABLE_CACHE[m] = table
    return _COMP_TABLE_CACHE[m]


def group_permutation_table(cfg):
    """Public accessor: (|S_m|, m) permutation rows for ``cfg.p`` = m!."""
    return _perm_table(_degree_from_order(cfg.p)).clone()


def group_composition_table(cfg):
    """Public accessor: (|S_m|, |S_m|) composition-index table for cfg.p."""
    return _composition_table(_degree_from_order(cfg.p)).clone()


def _build_group_dataset(cfg):
    n = cfg.p
    m = _degree_from_order(n)
    table = _composition_table(m)  # (n, n)
    a = torch.arange(n).repeat_interleave(n)  # (n^2,)
    b = torch.arange(n).repeat(n)  # (n^2,)
    eq = torch.full_like(a, n)  # '=' token id p (as in modadd)
    x = torch.stack([a, b, eq], dim=1)  # (n^2, 3)
    y = table[a, b]  # (n^2,) index of perm_a . perm_b

    g = torch.Generator().manual_seed(cfg.split_seed)
    perm = torch.randperm(n * n, generator=g)
    n_train = int(cfg.train_frac * n * n)
    tr, te = perm[:n_train], perm[n_train:]
    return x[tr], y[tr], x[te], y[te]


class BatchSampler:
    """Deterministic minibatch-order sampler driven by an explicit torch.Generator."""

    def __init__(self, n: int, batch_size: int, seed: int):
        self.n = n
        self.batch_size = batch_size
        self.gen = torch.Generator().manual_seed(seed)
        self._perm = None
        self._pos = 0
        self._pending_swaps = None

    def next_batch_idx(self, max_size: int | None = None) -> torch.Tensor:
        """Return the next deterministic batch, optionally capped in size."""
        if max_size is not None and max_size <= 0:
            raise ValueError("max_size must be positive when provided")
        if self._perm is None or self._pos >= self.n:
            self._perm = torch.randperm(self.n, generator=self.gen)
            if self._pending_swaps is not None:
                for i, j in self._pending_swaps:
                    self._perm[i], self._perm[j] = self._perm[j].clone(), self._perm[i].clone()
                self._pending_swaps = None
            self._pos = 0
        if max_size is None:
            idx = self._perm[self._pos : self._pos + self.batch_size]
            self._pos += self.batch_size
            return idx

        take = min(self.batch_size, max_size)
        idx = self._perm[self._pos : self._pos + take]
        self._pos += len(idx)
        return idx

    def get_state(self):
        return {
            "gen": self.gen.get_state(),
            "perm": None if self._perm is None else self._perm.clone(),
            "pos": self._pos,
        }

    def set_state(self, s):
        self.gen.set_state(s["gen"])
        self._perm = None if s["perm"] is None else s["perm"].clone()
        self._pos = s["pos"]
        self._pending_swaps = None

    def reseed(self, seed: int, first_perm_swaps=None):
        """Branching: new minibatch order from here on."""
        self.gen = torch.Generator().manual_seed(seed)
        self._perm = None
        self._pos = 0
        self._pending_swaps = first_perm_swaps
