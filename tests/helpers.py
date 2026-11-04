"""Shared, cached synthetic datasets for the check tests."""

from __future__ import annotations

from functools import cache

from recsys_audit.synthetic import SyntheticDataset, make_dataset

N_USERS = 300
N_ITEMS = 200
SEED = 7


@cache
def dataset(*flaws: str, n_items: int = N_ITEMS) -> SyntheticDataset:
    """Synthetic dataset with the given flaws (cached; treat as read-only)."""
    return make_dataset(N_USERS, n_items, seed=SEED, inject=set(flaws))
