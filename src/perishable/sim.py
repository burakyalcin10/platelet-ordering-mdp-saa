"""Vectorized daily simulation of a perishable item with oldest-first issuing.

Day t: (1) yesterday's order arrives with m days of life; (2) demand is served oldest first and
unmet demand is bought in an emergency (no backlog); (3) leftover units with 1 day of life expire;
(4) the rest age by one day; (5) the policy orders for day t+1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SimResult:
    demand: np.ndarray       # totals per path after warm-up
    waste: np.ndarray
    shortage: np.ndarray
    onhand: np.ndarray       # sum of end-of-day stock
    days: int
    arrived_all: np.ndarray  # whole-run totals (including warm-up)
    used_all: np.ndarray
    waste_all: np.ndarray
    final_stock: np.ndarray
    daily: dict | None = None


def simulate(policy, demand: np.ndarray, start_weekday: int, m: int, warmup: int,
             record: bool = False) -> SimResult:
    demand = np.asarray(demand, dtype=np.int64)
    n, horizon = demand.shape
    days = horizon - warmup
    x = np.zeros((n, m - 1), dtype=np.int64)
    hist = np.zeros((n, 7), dtype=np.int64)
    hcount = 0
    q = np.asarray(policy.order(x, start_weekday % 7, hist[:, 7:]), dtype=np.int64)

    tot = {k: np.zeros(n, dtype=np.int64) for k in ("demand", "waste", "shortage", "onhand")}
    arrived = np.zeros(n, dtype=np.int64)
    used = np.zeros(n, dtype=np.int64)
    wasted = np.zeros(n, dtype=np.int64)
    daily = {k: np.zeros((n, days), dtype=np.int64) for k in tot} if record else None

    for t in range(horizon):
        inv = np.concatenate([x, q[:, None]], axis=1)  # column j: j+1 days of life
        arrived += q
        d = demand[:, t]
        rem = d.copy()
        for j in range(m):
            take = np.minimum(inv[:, j], rem)
            inv[:, j] -= take
            rem -= take
        shortage = rem
        used += d - rem
        waste = inv[:, 0].copy()
        wasted += waste
        x = inv[:, 1:]
        onhand = x.sum(axis=1)

        if t >= warmup:
            k = t - warmup
            for name, val in (("demand", d), ("waste", waste), ("shortage", shortage), ("onhand", onhand)):
                tot[name] += val
                if record:
                    daily[name][:, k] = val

        hist[:, :-1] = hist[:, 1:]
        hist[:, -1] = d
        hcount = min(hcount + 1, 7)
        q = np.asarray(policy.order(x, (start_weekday + t + 1) % 7, hist[:, 7 - hcount:]),
                       dtype=np.int64)

    return SimResult(
        demand=tot["demand"].astype(float), waste=tot["waste"].astype(float),
        shortage=tot["shortage"].astype(float), onhand=tot["onhand"].astype(float), days=days,
        arrived_all=arrived, used_all=used, waste_all=wasted, final_stock=x.sum(axis=1),
        daily=daily,
    )


def mean_cost(res: SimResult, p: float, h: float) -> np.ndarray:
    """Average cost per day per path, in units of the regular purchase price."""
    return (res.waste + p * res.shortage + h * res.onhand) / res.days


def rates(res: SimResult) -> tuple[float, float]:
    """Pooled (waste / demand, shortage / demand) over all paths."""
    total = res.demand.sum()
    return float(res.waste.sum() / total), float(res.shortage.sum() / total)
