"""Disjoint branch-seed blocks."""

import hashlib

BLOCK = 1000

DOMAINS = {"s02": 0, "s03": 1, "s05": 2, "adhoc": 3}


def seed_block(domain: str, ident: str) -> int:
    """First seed of the block owned by (domain, ident)."""
    h = int.from_bytes(hashlib.sha256(ident.encode()).digest()[:4], "big") >> 2  # 30 bits
    return ((DOMAINS[domain] << 30) | h) * BLOCK
