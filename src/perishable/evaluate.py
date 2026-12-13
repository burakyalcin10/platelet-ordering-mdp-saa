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


def yearly_at(rows: pd.DataFrame, alpha: float):
    """Yearly (demand, shortage rate, waste rate) of one family at pooled shortage ``alpha``.

    The pooled frontier interpolates between the two parameters whose pooled shortage brackets
    ``alpha`` (as ``frontier_value`` does); the yearly rates use the same weight. None outside it.
    """
    tot = rows.groupby("param")[["demand", "waste", "shortage"]].sum()
    s = (tot.shortage / tot.demand).sort_values(kind="stable")
    if len(s) < 2 or not s.iloc[0] <= alpha <= s.iloc[-1]:
        return None
    i = int(np.clip(np.searchsorted(s.to_numpy(), alpha) - 1, 0, len(s) - 2))
    step = s.iloc[i + 1] - s.iloc[i]
    lam = (alpha - s.iloc[i]) / step if step > 0 else 0.0
    lo = rows[rows.param == s.index[i]].set_index("year").sort_index()
    hi = rows[rows.param == s.index[i + 1]].set_index("year").sort_index()
    rate = lambda f: (1 - lam) * lo[f] / lo.demand + lam * hi[f] / hi.demand
    return lo.demand, rate("shortage"), rate("waste")


def split_pooled_gain(ref: pd.DataFrame, new: pd.DataFrame, alpha: float) -> tuple[float, float, float]:
    """Pooled waste gain ``ref - new`` at shortage ``alpha``, split into (total, between years, within years).

    The between-year part is what ``ref`` would gain by spreading its shortage over the years as
    ``new`` does, read off ref's own yearly frontiers; the within-year part is the rest. Rows hold
    year, param, demand, waste and shortage of the same years for both families. The parts are NaN
    when a yearly shortage rate of ``new`` lies outside ref's yearly frontier, all three outside
    either pooled frontier.
    """
    a, b = yearly_at(ref, alpha), yearly_at(new, alpha)
    if a is None or b is None:
        return float("nan"), float("nan"), float("nan")
    demand = a[0]
    pooled = lambda w: float(np.sum(demand.to_numpy() * w.to_numpy()) / demand.sum())   # NaN stays NaN
    ref_at_new = pd.Series({y: frontier_value((g.shortage / g.demand).to_numpy(), (g.waste / g.demand).to_numpy(),
                                              float(b[1][y])) for y, g in ref.groupby("year")})
    moved = pooled(ref_at_new.reindex(demand.index))
    return pooled(a[2]) - pooled(b[2]), pooled(a[2]) - moved, moved - pooled(b[2])
