"""Ordering policies. All act at the end of a day and order for the next day.

``x`` has shape (N, m-1): column j-1 holds units with j days of life left at the start of the
next day. ``history`` has shape (N, k), k <= 7: the last k days of demand, oldest first.
"""
from __future__ import annotations

import math
from typing import Protocol, Sequence

import numpy as np

from .demand import WeekdayDemand


class Policy(Protocol):
    def order(self, x: np.ndarray, next_weekday: int, history: np.ndarray) -> np.ndarray: ...


class BaseStock:
    """Order up to S total units on hand."""

    def __init__(self, S: int) -> None:
        self.S = int(S)

    def order(self, x, next_weekday, history):
        return np.maximum(0, self.S - x.sum(axis=1)).astype(np.int64)


class WeekdayBaseStock:
    """Order up to S[w], where w is the weekday of the day the order will serve."""

    def __init__(self, S: Sequence[int]) -> None:
        self.S = np.asarray(S, dtype=np.int64)
        if self.S.shape != (7,):
            raise ValueError("WeekdayBaseStock needs 7 levels")

    def order(self, x, next_weekday, history):
        return np.maximum(0, self.S[next_weekday] - x.sum(axis=1)).astype(np.int64)


def textbook_policy(wd: WeekdayDemand, z: float) -> WeekdayBaseStock:
    """Textbook level that ignores perishability: S_w = ceil(mean_w + z * sd_w), at least 0."""
    levels = [max(0, math.ceil(m + z * math.sqrt(v))) for m, v in zip(wd.mean, wd.var)]
    return WeekdayBaseStock(levels)


class Rule:
    """Practitioner rule of thumb: keep k days of recent average use on hand.

    avg7 = mean demand of the last (up to) 7 days in ``history``; when ``history`` has no
    columns yet, ``fallback_mean`` (the mean demand of the fitting year) is used instead.
    Order q = max(0, ceil(k * avg7) - units on hand).

    The target is computed as k * sum / n, not k * (sum / n): k is a multiple of 1/8 and the sum is
    an integer, so k * sum is exact and an integer target stays an integer. The other order can
    land a hair above an integer (k = 1.75, sum = 116: 29.000000000000004) and order one unit more.
    """

    def __init__(self, k: float, fallback_mean: float) -> None:
        self.k = float(k)
        self.fallback_mean = float(fallback_mean)

    def order(self, x: np.ndarray, next_weekday: int, history: np.ndarray) -> np.ndarray:
        on_hand = x.sum(axis=1)
        n = history.shape[1]
        if n == 0:
            target = np.full(on_hand.shape, self.k * self.fallback_mean)
        else:
            target = self.k * history.sum(axis=1) / n
        return np.maximum(0, np.ceil(target) - on_hand).astype(np.int64)
