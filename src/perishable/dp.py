"""Exact average-cost dynamic programming for the periodic perishable MDP.

Decision epoch: end of a day. State x = (x_1, ..., x_{m-1}), x_j = units with j days of life at
the start of the next day; the order q arrives before that day's demand with m days of life.
V[w] is the relative value when the upcoming day has weekday w (row w of the demand pmf).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

# Above this many (state, order, demand) entries the transition tables are built per order
# quantity inside every Bellman step instead of being stored.
_STORE_LIMIT = 40_000_000


@dataclass
class Transitions:
    next_idx: np.ndarray   # (S, Q, D) int32
    waste: np.ndarray      # (S, Q, D)
    shortage: np.ndarray
    onhand: np.ndarray


@dataclass
class DPSolution:
    g: float               # optimal long-run average cost per day
    actions: np.ndarray    # (P, S) optimal order quantity
    V: np.ndarray          # (P, S) relative values
    n_states: int
    cycles: int
    seconds: float
    hit_bound: bool
    status: str            # "solved" | "timeout"
    qmax: int


def _states(m: int, qmax: int) -> np.ndarray:
    dims = (qmax + 1,) * (m - 1)
    n = int(np.prod(dims))
    return np.stack(np.unravel_index(np.arange(n), dims), axis=1).astype(np.int64)


def _strides(m: int, qmax: int) -> np.ndarray:
    return (qmax + 1) ** np.arange(m - 2, -1, -1, dtype=np.int64)


def _for_q(X: np.ndarray, q: int, m: int, dmax: int, strides: np.ndarray):
    """Outcomes for every state and demand d = 0..dmax given order q: arrays of shape (S, D)."""
    S = X.shape[0]
    D = dmax + 1
    inv = np.empty((S, D, m), dtype=np.int64)
    inv[:, :, : m - 1] = X[:, None, :]
    inv[:, :, m - 1] = q
    rem = np.broadcast_to(np.arange(D, dtype=np.int64), (S, D)).copy()
    for j in range(m):
        take = np.minimum(inv[:, :, j], rem)
        inv[:, :, j] -= take
        rem -= take
    nxt = inv[:, :, 1:]
    next_idx = (nxt * strides).sum(axis=2).astype(np.int32)
    return next_idx, inv[:, :, 0], rem, nxt.sum(axis=2)


def transition_tables(m: int, qmax: int, dmax: int, q_values: np.ndarray | None = None) -> Transitions:
    X = _states(m, qmax)
    strides = _strides(m, qmax)
    qs = np.arange(qmax + 1) if q_values is None else np.asarray(q_values)
    parts = [_for_q(X, int(q), m, dmax, strides) for q in qs]
    stack = [np.stack([p[i] for p in parts], axis=1) for i in range(4)]
    return Transitions(stack[0], stack[1].astype(np.int32), stack[2].astype(np.int32),
                       stack[3].astype(np.int32))


def solve_rvi(pmf: np.ndarray, m: int, p: float, h: float, qmax: int | None = None,
              tol: float = 1e-7, max_cycles: int = 5000,
              time_budget_s: float | None = None) -> DPSolution:
    if m < 2:
        raise ValueError("m must be at least 2")
    pmf = np.atleast_2d(np.asarray(pmf, dtype=float))
    P, D = pmf.shape
    dmax = D - 1
    qm: int = dmax if qmax is None else int(qmax)
    X = _states(m, qm)
    S, Q = X.shape[0], qm + 1
    strides = _strides(m, qm)
    start = time.perf_counter()

    stored = S * Q * D <= _STORE_LIMIT
    tr, exp_cost = None, None
    if stored:
        tr = transition_tables(m, qm, dmax)
        stage = tr.waste + p * tr.shortage + h * tr.onhand           # (S, Q, D)
        exp_cost = np.einsum("sqd,wd->wsq", stage, pmf)              # (P, S, Q)

    def q_values(w: int, v_next: np.ndarray) -> np.ndarray:
        if tr is not None and exp_cost is not None:
            return exp_cost[w] + v_next[tr.next_idx] @ pmf[w]
        out = np.empty((S, Q))
        for q in range(Q):
            nidx, wst, sh, oh = _for_q(X, q, m, dmax, strides)
            out[:, q] = (wst + p * sh + h * oh + v_next[nidx]) @ pmf[w]
        return out

    V = np.zeros((P, S))
    actions = np.zeros((P, S), dtype=np.int64)
    status, g, cycles = "solved", float("nan"), 0
    for cycles in range(1, max_cycles + 1):
        V_new = np.empty_like(V)
        for w in range(P - 1, -1, -1):
            v_next = V[0] if w == P - 1 else V_new[w + 1]
            qv = q_values(w, v_next)
            actions[w] = qv.argmin(axis=1)
            V_new[w] = qv[np.arange(S), actions[w]]
        diff = V_new[0] - V[0]
        g = float(diff.mean() / P)
        V = V_new - V_new[0, 0]
        if diff.max() - diff.min() < tol:
            break
        if time_budget_s is not None and time.perf_counter() - start > time_budget_s:
            status = "timeout"
            break
    else:
        status = "max_cycles"                                        # ran out of sweeps, not converged
    hit = bool((actions == qm).any())                                # an optimal order at the largest allowed one
    return DPSolution(g=g, actions=actions, V=V, n_states=S, cycles=cycles,
                      seconds=time.perf_counter() - start, hit_bound=hit, status=status, qmax=qm)


class DPPolicy:
    """Looks up the optimal order of a DP solution; stock above qmax per age is clipped."""

    def __init__(self, sol: DPSolution, m: int) -> None:
        self.sol = sol
        self.m = m
        self.strides = _strides(m, sol.qmax)

    def order(self, x: np.ndarray, next_weekday: int, history: np.ndarray) -> np.ndarray:
        idx = (np.clip(x, 0, self.sol.qmax) * self.strides).sum(axis=1)
        row = next_weekday % self.sol.actions.shape[0]
        return self.sol.actions[row, idx].astype(np.int64)
