"""Walk-forward replay on real demand, frontier interpolation and block bootstrap."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .data import year_frame
from .sim import SimResult, simulate


def fit_window(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """The only data allowed for fitting/optimizing a policy tested in ``year``: year - 1."""
    return year_frame(df, year - 1)


def replay(policy, df: pd.DataFrame, year: int, m: int, warmup: int = 28) -> SimResult:
    """Run ``policy`` on the real demand of ``year``; the last ``warmup`` days of year-1 warm it up."""
    prev = year_frame(df, year - 1).tail(warmup)
    cur = year_frame(df, year)
    demand = np.concatenate([prev.demand.values, cur.demand.values])[None, :]
    start = int(prev.weekday.iloc[0]) if warmup > 0 else int(cur.weekday.iloc[0])
    return simulate(policy, demand, start, m, warmup, record=True)


def frontier_value(shortage: np.ndarray, waste: np.ndarray, alpha: float) -> float:
    """Waste rate at shortage rate ``alpha`` by linear interpolation; NaN outside the range."""
    shortage, waste = np.asarray(shortage, float), np.asarray(waste, float)
    order = np.argsort(shortage, kind="stable")
    s, w = shortage[order], waste[order]
    if len(s) == 0 or alpha < s[0] or alpha > s[-1]:
        return float("nan")
    return float(np.interp(alpha, s, w))


def _rates(totals: dict[float, dict[str, float]]) -> tuple[np.ndarray, np.ndarray]:
    keys = sorted(totals)
    s = np.array([totals[k]["shortage"] / totals[k]["demand"] for k in keys])
    w = np.array([totals[k]["waste"] / totals[k]["demand"] for k in keys])
    return s, w


def bootstrap_diff(daily_a: dict, daily_b: dict, alpha: float, seed: int, n_boot: int = 2000,
                   block: int = 7) -> tuple[float, float, float]:
    """Waste-rate difference (a - b) at shortage rate ``alpha`` with a moving-block bootstrap CI.

    ``daily_x`` maps a policy parameter to daily arrays ``waste``, ``shortage``, ``demand`` over
    the same days. Both families are resampled with the same block starts.
    """
    def point(daily):
        tot = {k: {f: float(v[f].sum()) for f in ("waste", "shortage", "demand")} for k, v in daily.items()}
        return frontier_value(*_rates(tot), alpha)

    est = point(daily_a) - point(daily_b)
    T = len(next(iter(daily_a.values()))["demand"])
    n_blocks = T // block
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, T - block + 1, size=(n_boot, n_blocks))

    def boot_totals(daily):
        out = {}
        for k, v in daily.items():
            out[k] = {}
            for f in ("waste", "shortage", "demand"):
                c = np.concatenate([[0.0], np.cumsum(v[f], dtype=float)])
                window = c[block:] - c[:-block]                 # sum over [i, i+block)
                out[k][f] = window[starts].sum(axis=1)          # (n_boot,)
        return out

    ta, tb = boot_totals(daily_a), boot_totals(daily_b)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        ra = frontier_value(*_rates({k: {f: v[f][i] for f in v} for k, v in ta.items()}), alpha)
        rb = frontier_value(*_rates({k: {f: v[f][i] for f in v} for k, v in tb.items()}), alpha)
        diffs[i] = ra - rb
    ok = ~np.isnan(diffs)
    if np.isnan(est) or ok.sum() == 0:
        return float("nan"), float("nan"), float("nan")
    if ok.mean() < 0.95:
        warnings.warn(f"{(~ok).mean():.1%} of bootstrap resamples fell outside a frontier")
    lo, hi = np.percentile(diffs[ok], [2.5, 97.5])
    clean = lambda v: 0.0 if abs(v) < 1e-12 else float(v)
    return clean(est), clean(lo), clean(hi)
