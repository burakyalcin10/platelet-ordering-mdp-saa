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
