"""Pareto ranking and diversity selection for minimization objectives."""

from __future__ import annotations

import numpy as np


def pareto_order(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return nondomination ranks and NSGA-II crowding distances."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or not values.shape[1] or not np.all(np.isfinite(values)):
        raise ValueError("Pareto objectives must be a finite two-dimensional array.")
    count = len(values)
    ranks = np.full(count, -1, dtype=int)
    crowding = np.zeros(count)
    dominates = (
        np.all(values[:, None, :] <= values[None, :, :], axis=2)
        & np.any(values[:, None, :] < values[None, :, :], axis=2)
    )
    dominated_by = dominates.sum(axis=0)
    level = 0
    while np.any(ranks < 0):
        front = np.flatnonzero((ranks < 0) & (dominated_by == 0))
        ranks[front] = level
        if len(front) <= 2:
            crowding[front] = np.inf
        else:
            for col in range(values.shape[1]):
                order = front[np.argsort(values[front, col], kind="stable")]
                span = values[order[-1], col] - values[order[0], col]
                if span == 0:
                    continue
                crowding[order[0]] = crowding[order[-1]] = np.inf
                crowding[order[1:-1]] += (
                    values[order[2:], col] - values[order[:-2], col]
                ) / span
        dominated_by -= dominates[front].sum(axis=0)
        level += 1
    return ranks, crowding


def pareto_select(values: np.ndarray, limit: int, *, front_only: bool = False) -> list[int]:
    """Select by nondomination and descending crowding, breaking ties by input order."""
    ranks, crowding = pareto_order(values)
    indices = range(len(ranks))
    if front_only:
        indices = [index for index in indices if ranks[index] == 0]
    return sorted(indices, key=lambda index: (ranks[index], -crowding[index], index))[:limit]
