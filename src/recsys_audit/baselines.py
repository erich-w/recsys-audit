"""Simple popularity baselines computed from the training split.

* **MostPop** ranks items by their number of training interactions.
* **RecentPop** ranks items by their number of interactions in the final ``window`` share of
  the training timeline, falling back to all-time popularity for the remaining slots.

Ties are broken by item id so results are deterministic. Both baselines can exclude each
user's history (train + valid items) and can be restricted to sampled candidate sets, so they
follow the same protocol as the model they are compared with.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence

import pandas as pd

from recsys_audit.data import Interactions, PredictionRun

__all__ = [
    "most_pop",
    "popularity_ranking",
    "recent_pop",
    "user_histories",
]


def popularity_ranking(train: pd.DataFrame) -> list[str]:
    """Item ids ordered by interaction count (descending), ties by item id (ascending)."""
    if train.empty:
        return []
    counts = train["item_id"].value_counts()
    frame = pd.DataFrame({"item_id": counts.index.astype(str), "count": counts.to_numpy()})
    frame = frame.sort_values(["count", "item_id"], ascending=[False, True], kind="stable")
    return list(frame["item_id"])


def user_histories(interactions: Interactions) -> dict[str, set[str]]:
    """Items each user interacted with before the test split (train + valid)."""
    history = interactions.df.loc[interactions.df["split"] != "test"]
    grouped = history.groupby("user_id")["item_id"].agg(set)
    return {str(user): items for user, items in grouped.items()}


def _rank(
    name: str,
    order: Sequence[str],
    users: Iterable[str],
    n: int,
    histories: Mapping[str, set[str]] | None,
    candidates: Mapping[str, Sequence[str]] | None,
) -> PredictionRun:
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    position = {item: i for i, item in enumerate(order)}
    unknown = len(order)
    ranked: dict[str, tuple[str, ...]] = {}
    pools: dict[str, tuple[str, ...]] = {}

    for user in users:
        seen = histories.get(user, set()) if histories is not None else set()
        if candidates is not None:
            pool = tuple(candidates[user])
            pools[user] = pool
            allowed = [item for item in pool if item not in seen]
            allowed.sort(key=lambda item: (position.get(item, unknown), item))
            ranked[user] = tuple(allowed[:n])
            continue
        top: list[str] = []
        for item in order:
            if item not in seen:
                top.append(item)
                if len(top) == n:
                    break
        ranked[user] = tuple(top)

    return PredictionRun(name=name, ranked_items=ranked, candidates=pools if candidates else None)


def most_pop(
    interactions: Interactions,
    users: Iterable[str],
    n: int,
    *,
    exclude_seen: bool = True,
    candidates: Mapping[str, Sequence[str]] | None = None,
) -> PredictionRun:
    """Top-``n`` most popular training items for each user.

    Args:
        interactions: Source of the training split (and user histories).
        users: Users to produce recommendations for.
        n: Length of each ranked list.
        exclude_seen: Skip items in the user's train + valid history.
        candidates: If given, rank only each user's candidate set (sampled evaluation).
    """
    histories = user_histories(interactions) if exclude_seen else None
    order = popularity_ranking(interactions.train)
    return _rank("MostPop", order, users, n, histories, candidates)


def recent_pop(
    interactions: Interactions,
    users: Iterable[str],
    n: int,
    *,
    window: float = 0.1,
    exclude_seen: bool = True,
    candidates: Mapping[str, Sequence[str]] | None = None,
) -> PredictionRun:
    """Top-``n`` items by popularity in the final ``window`` share of the training timeline.

    Slots the recent window cannot fill are filled by all-time popularity. Arguments as in
    :func:`most_pop`.
    """
    if not 0.0 < window <= 1.0:
        raise ValueError(f"window must be in (0, 1], got {window}")
    train = interactions.train
    order = popularity_ranking(train)
    if not train.empty:
        t_min, t_max = int(train["timestamp"].min()), int(train["timestamp"].max())
        cutoff = t_max - window * (t_max - t_min)
        recent = popularity_ranking(train.loc[train["timestamp"] >= cutoff])
        recent_set = set(recent)
        order = recent + [item for item in order if item not in recent_set]
    histories = user_histories(interactions) if exclude_seen else None
    return _rank("RecentPop", order, users, n, histories, candidates)
