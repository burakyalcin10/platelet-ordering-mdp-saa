"""Exact average-cost dynamic programming for the periodic perishable MDP.

Decision epoch: end of a day. State x = (x_1, ..., x_{m-1}), x_j = units with j days of life at
the start of the next day; the order q arrives before that day's demand with m days of life.
V[w] is the relative value when the upcoming day has weekday w (row w of the demand pmf).

Pruned model: the stock after ordering is at most qmax, sum(x) + q <= qmax. The set is closed,
because stock only falls during a day, so it is an exact MDP of its own. It extends the earlier
per-class bound x_j <= dmax to the total: stock beyond the largest daily demand cannot be used up the
next day. ``hit_bound`` reports whether an optimal order fills the cap; when it does not, the cap was
not active. Compared with the full grid (qmax + 1)^(m-1) this removes most states and orders.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

# Above this many (state-order pair, demand) entries the next-state table is rebuilt in chunks
# inside every Bellman step instead of being stored.
_STORE_LIMIT = 60_000_000
_CHUNK_ENTRIES = 4_000_000


@dataclass
class Model:
    """Pruned state-order pairs. Pairs are grouped by state, with q = 0, 1, ... inside a group."""
    m: int
    qmax: int
    X: np.ndarray          # (S, m-1) states with sum(x) <= qmax
    lookup: np.ndarray     # full-grid index (base qmax+1) -> state index, -1 outside the model
    strides: np.ndarray    # full-grid strides
    s_idx: np.ndarray      # (n,) state of each pair
    q: np.ndarray          # (n,) order of each pair
    starts: np.ndarray     # (S,) first pair of each state

    @property
    def n_states(self) -> int:
        return self.X.shape[0]

    @property
    def n_pairs(self) -> int:
        return len(self.q)

    def index(self, x: np.ndarray) -> np.ndarray:
        """State index of each row of ``x``; -1 where a class exceeds qmax or the total does."""
        x = np.asarray(x, dtype=np.int64)
        idx = np.full(x.shape[0], -1, dtype=np.int64)
        ok = (x <= self.qmax).all(axis=1) & (x >= 0).all(axis=1)
        idx[ok] = self.lookup[(x[ok] * self.strides).sum(axis=1)]
        return idx


@dataclass
class Transitions:
    model: Model
    next_idx: np.ndarray   # (n, D) int32 state index of the next state
    waste: np.ndarray      # (n, D)
    shortage: np.ndarray
    onhand: np.ndarray


@dataclass
class DPSolution:
    g: float               # optimal long-run average cost per day
    actions: np.ndarray    # (P, S) optimal order quantity, states in Model order
    V: np.ndarray          # (P, S) relative values
    n_states: int
    n_pairs: int           # state-order pairs per weekday
    cycles: int
    seconds: float
    hit_bound: bool
    status: str            # "solved" | "timeout" | "max_cycles"
    qmax: int
    model: Model


def _strides(m: int, qmax: int) -> np.ndarray:
    return (qmax + 1) ** np.arange(m - 2, -1, -1, dtype=np.int64)


def build_model(m: int, qmax: int) -> Model:
    L = qmax + 1
    grid = np.stack(np.unravel_index(np.arange(L ** (m - 1)), (L,) * (m - 1)), axis=1).astype(np.int64)
    keep = grid.sum(axis=1) <= qmax
    X = grid[keep]
    lookup = np.full(L ** (m - 1), -1, dtype=np.int64)
    lookup[np.nonzero(keep)[0]] = np.arange(len(X))
    counts = qmax + 1 - X.sum(axis=1)
    s_idx = np.repeat(np.arange(len(X)), counts)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    q = np.arange(len(s_idx)) - starts[s_idx]
    return Model(m, qmax, X, lookup, _strides(m, qmax), s_idx, q, starts)


def _outcomes(model: Model, lo: int, hi: int, D: int):
    """Next state, waste, shortage and end-of-day stock of pairs lo..hi-1 for d = 0..D-1: (k, D)."""
    m = model.m
    k = hi - lo
    inv = np.empty((k, D, m), dtype=np.int64)
    inv[:, :, : m - 1] = model.X[model.s_idx[lo:hi]][:, None, :]
    inv[:, :, m - 1] = model.q[lo:hi, None]
    rem = np.broadcast_to(np.arange(D, dtype=np.int64), (k, D)).copy()
    for j in range(m):
        take = np.minimum(inv[:, :, j], rem)
        inv[:, :, j] -= take
        rem -= take
    nxt = inv[:, :, 1:]
    next_idx = model.lookup[(nxt * model.strides).sum(axis=2)].astype(np.int32)
    return next_idx, inv[:, :, 0], rem, nxt.sum(axis=2)


def _chunks(model: Model, D: int):
    step = max(1, _CHUNK_ENTRIES // max(D, 1))
    for lo in range(0, model.n_pairs, step):
        yield lo, min(model.n_pairs, lo + step)


def transition_tables(m: int, qmax: int, dmax: int) -> Transitions:
    model = build_model(m, qmax)
    D = dmax + 1
    parts = [_outcomes(model, lo, hi, D) for lo, hi in _chunks(model, D)]
    cat = [np.concatenate([p[i] for p in parts]) for i in range(4)]
    return Transitions(model, cat[0], cat[1].astype(np.int32), cat[2].astype(np.int32), cat[3].astype(np.int32))


def _segment_argmin(values: np.ndarray, starts: np.ndarray):
    """Minimum of each segment and the position of its first minimizer (ties: smallest order)."""
    best = np.minimum.reduceat(values, starts)
    seg_len = np.diff(np.append(starts, len(values)))
    pos = np.where(values == np.repeat(best, seg_len), np.arange(len(values)), len(values))
    return best, np.minimum.reduceat(pos, starts)


def solve_rvi(pmf: np.ndarray, m: int, p: float, h: float, qmax: int | None = None,
              tol: float = 1e-7, max_cycles: int = 5000,
              time_budget_s: float | None = None) -> DPSolution:
    if m < 2:
        raise ValueError("m must be at least 2")
    pmf = np.atleast_2d(np.asarray(pmf, dtype=float))
    P, D = pmf.shape
    dmax = D - 1
    qm: int = dmax if qmax is None else int(qmax)
    start = time.perf_counter()
    model = build_model(m, qm)
    S, n = model.n_states, model.n_pairs

    stored = n * D <= _STORE_LIMIT
    next_idx = None
    exp_cost = np.empty((n, P))                                      # expected stage cost per pair and weekday
    if stored:
        tr = transition_tables(m, qm, dmax)
        next_idx = tr.next_idx
        exp_cost[:] = (tr.waste + p * tr.shortage + h * tr.onhand) @ pmf.T
        del tr
    else:
        for lo, hi in _chunks(model, D):
            _, wst, sh, oh = _outcomes(model, lo, hi, D)
            exp_cost[lo:hi] = (wst + p * sh + h * oh) @ pmf.T

    def q_values(w: int, v_next: np.ndarray) -> np.ndarray:
        if next_idx is not None:
            return exp_cost[:, w] + v_next[next_idx] @ pmf[w]
        out = np.empty(n)
        for lo, hi in _chunks(model, D):
            nidx = _outcomes(model, lo, hi, D)[0]
            out[lo:hi] = exp_cost[lo:hi, w] + v_next[nidx] @ pmf[w]
        return out

    V = np.zeros((P, S))
    first = np.zeros((P, S), dtype=np.int64)                         # pair index of the optimal order
    status, g, cycles = "solved", float("nan"), 0
    for cycles in range(1, max_cycles + 1):
        V_new = np.empty_like(V)
        for w in range(P - 1, -1, -1):
            v_next = V[0] if w == P - 1 else V_new[w + 1]
            V_new[w], first[w] = _segment_argmin(q_values(w, v_next), model.starts)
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
    actions = model.q[first]
    room = qm - model.X.sum(axis=1)                                  # largest order each state may place
    hit = bool(((actions == room[None, :]) & (room[None, :] > 0)).any())   # an optimal order fills the cap
    return DPSolution(g=g, actions=actions, V=V, n_states=S, n_pairs=n, cycles=cycles,
                      seconds=time.perf_counter() - start, hit_bound=hit, status=status, qmax=qm, model=model)


class DPPolicy:
    """Looks up the optimal order of a DP solution; orders nothing in a state outside the model."""

    def __init__(self, sol: DPSolution, m: int) -> None:
        if m != sol.model.m:
            raise ValueError(f"solution is for m = {sol.model.m}, not {m}")
        self.sol = sol
        self.m = m

    def order(self, x: np.ndarray, next_weekday: int, history: np.ndarray) -> np.ndarray:
        idx = self.sol.model.index(x)
        row = next_weekday % self.sol.actions.shape[0]
        out = np.zeros(len(idx), dtype=np.int64)
        ok = idx >= 0
        out[ok] = self.sol.actions[row, idx[ok]]
        return out
