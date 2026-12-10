"""Weekday-dependent demand: negative binomial (or Poisson) by the method of moments."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class WeekdayDemand:
    mean: np.ndarray  # shape (7,) or (1,) when pooled
    var: np.ndarray


def fit_weekday(demand: np.ndarray, weekday: np.ndarray) -> WeekdayDemand:
    demand = np.asarray(demand, dtype=float)
    weekday = np.asarray(weekday)
    means, vars_ = np.zeros(7), np.zeros(7)
    for w in range(7):
        x = demand[weekday == w]
        means[w] = x.mean()
        vars_[w] = x.var(ddof=1) if len(x) > 1 else x.mean()
    return WeekdayDemand(means, vars_)


def pooled(wd: WeekdayDemand) -> WeekdayDemand:
    """Weekday-pooled single distribution (law of total variance)."""
    mean = wd.mean.mean()
    var = wd.var.mean() + wd.mean.var()
    return WeekdayDemand(np.array([mean]), np.array([var]))


def _dist(mean: float, var: float):
    if mean <= 0:
        return None
    if var > mean:
        return stats.nbinom(mean**2 / (var - mean), mean / var)
    return stats.poisson(mean)


def pmf_table(wd: WeekdayDemand, tail: float = 1e-6) -> np.ndarray:
    """Rows = weekdays (or 1 row); columns d = 0..dmax; the last column absorbs the tail mass."""
    dists = [_dist(m, v) for m, v in zip(wd.mean, wd.var)]
    dmax = max(int(d.ppf(1 - tail)) if d is not None else 0 for d in dists)
    dmax = max(dmax, 1)
    pmf = np.zeros((len(dists), dmax + 1))
    for i, d in enumerate(dists):
        if d is None:
            pmf[i, 0] = 1.0
            continue
        pmf[i, :-1] = d.pmf(np.arange(dmax))
        pmf[i, -1] = max(0.0, 1.0 - pmf[i, :-1].sum())
    return pmf


def sample_paths(wd: WeekdayDemand, start_weekday: int, n_paths: int, n_days: int,
                 rng: np.random.Generator) -> np.ndarray:
    """Integer demand (n_paths, n_days); day i uses weekday row (start_weekday + i) % 7."""
    out = np.zeros((n_paths, n_days), dtype=np.int64)
    rows = len(wd.mean)
    day_row = (start_weekday + np.arange(n_days)) % 7 if rows == 7 else np.zeros(n_days, int)
    for r in range(rows):
        cols = np.nonzero(day_row == r)[0]
        m, v = wd.mean[r], wd.var[r]
        if len(cols) == 0 or m <= 0:
            continue
        size = (n_paths, len(cols))
        if v > m:
            out[:, cols] = rng.negative_binomial(m**2 / (v - m), m / v, size=size)
        else:
            out[:, cols] = rng.poisson(m, size=size)
    return out
