"""Sample average approximation (SAA) with common random numbers for base-stock policies.

Every candidate is evaluated on the same demand paths. Candidates are evaluated in one batch by
stacking a copy of the paths per candidate, which keeps the CRN property and amortizes the
per-day loop of the simulator.
"""
from __future__ import annotations

import numpy as np

from .sim import mean_cost, simulate


def evaluate(policy, paths: np.ndarray, start_weekday: int, m: int, warmup: int,
             p: float, h: float) -> float:
    res = simulate(policy, paths, start_weekday, m, warmup)
    return float(mean_cost(res, p, h).mean())


class _RowLevels:
    """Weekday base stock with a different 7-vector of levels for each block of rows."""

    def __init__(self, levels: np.ndarray, n_paths: int) -> None:
        self.rows = np.repeat(np.asarray(levels, dtype=np.int64), n_paths, axis=0)  # (R*N, 7)

    def order(self, x, next_weekday, history):
        return np.maximum(0, self.rows[:, next_weekday] - x.sum(axis=1))


def _evaluate_many(levels: np.ndarray, paths, start_weekday, m, warmup, p, h) -> np.ndarray:
    """Mean cost of each candidate row of ``levels`` (R, 7) on the same paths."""
    R, N = levels.shape[0], paths.shape[0]
    res = simulate(_RowLevels(levels, N), np.tile(paths, (R, 1)), start_weekday, m, warmup)
    return mean_cost(res, p, h).reshape(R, N).mean(axis=1)


def optimize_base_stock(paths, start_weekday, m, warmup, p, h, s_max: int) -> tuple[int, float]:
    """Exhaustive search over S = 0..s_max; ties go to the smaller S."""
    cand = np.repeat(np.arange(s_max + 1)[:, None], 7, axis=1)
    J = _evaluate_many(cand, paths, start_weekday, m, warmup, p, h)
    best = int(np.argmin(J))
    return best, float(J[best])


def optimize_weekday_base_stock(paths, start_weekday, m, warmup, p, h, s_init: int, s_max: int,
                                radius: int = 8, max_cycles: int = 20) -> tuple[np.ndarray, float, int]:
    """Cyclic coordinate descent over the 7 weekday levels; keeps strict improvements only."""
    S = np.full(7, int(s_init), dtype=np.int64)
    best = float(_evaluate_many(S[None, :], paths, start_weekday, m, warmup, p, h)[0])
    n_evals = 1
    for _ in range(max_cycles):
        improved = False
        for w in range(7):
            values = np.arange(max(0, S[w] - radius), min(s_max, S[w] + radius) + 1)
            values = values[values != S[w]]
            if len(values) == 0:
                continue
            cand = np.repeat(S[None, :], len(values), axis=0)
            cand[:, w] = values
            J = _evaluate_many(cand, paths, start_weekday, m, warmup, p, h)
            n_evals += len(values)
            i = int(np.argmin(J))
            if J[i] < best - 1e-12:
                best, S = float(J[i]), cand[i].copy()
                improved = True
        if not improved:
            break
    return S, best, n_evals
