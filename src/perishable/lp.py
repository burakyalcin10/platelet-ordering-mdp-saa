"""The perishable MDP as a linear program over state-action frequencies (stationary demand).

Variables x(s, q) >= 0 are long-run frequencies of being in state s and ordering q. Balance
constraints make them a stationary distribution; a service constraint E[S] <= alpha * E[D] is
linear in x, so the constrained problem is solved exactly (the optimum may randomize).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .dp import transition_tables


@dataclass
class LPSolution:
    objective: float
    waste: float          # expected per day
    shortage: float
    onhand: float
    shortage_rate: float  # shortage / mean demand
    waste_rate: float
    n_vars: int
    n_cons: int
    seconds: float
    status: str


def _expected(pmf_row: np.ndarray, m: int):
    pmf_row = np.asarray(pmf_row, dtype=float)
    dmax = len(pmf_row) - 1
    tr = transition_tables(m, dmax, dmax)
    ew, es, eh = (arr @ pmf_row for arr in (tr.waste, tr.shortage, tr.onhand))  # (S, Q)
    return tr, ew, es, eh, float(np.arange(dmax + 1) @ pmf_row)


def solve_lp(pmf_row: np.ndarray, m: int, h: float, p: float | None = None,
             alpha: float | None = None) -> LPSolution:
    start = time.perf_counter()
    tr, ew, es, eh, mean_d = _expected(pmf_row, m)
    S, Q, D = tr.next_idx.shape
    n = S * Q
    k = np.arange(n)
    # balance: sum_q x(j,q) - sum_{s,q,d} pmf[d] x(s,q) [next(s,q,d) = j] = 0, plus sum x = 1
    rows = np.concatenate([k // Q, tr.next_idx.reshape(n, D).ravel(), np.full(n, S)])
    cols = np.concatenate([k, np.repeat(k, D), k])
    vals = np.concatenate([np.ones(n), -np.tile(np.asarray(pmf_row, float), n), np.ones(n)])
    A_eq = sparse.csr_matrix((vals, (rows, cols)), shape=(S + 1, n))
    b_eq = np.zeros(S + 1)
    b_eq[S] = 1.0
    c = (ew + h * eh).ravel()
    if p is not None:
        c = c + p * es.ravel()
    A_ub = b_ub = None
    if alpha is not None:
        A_ub = sparse.csr_matrix(es.ravel()[None, :])
        b_ub = np.array([alpha * mean_d])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if res.status != 0:
        nan = float("nan")
        return LPSolution(nan, nan, nan, nan, nan, nan, n, S + 1 + (alpha is not None),
                          time.perf_counter() - start, str(res.message))
    x = res.x
    w, s, o = float(ew.ravel() @ x), float(es.ravel() @ x), float(eh.ravel() @ x)
    return LPSolution(float(res.fun), w, s, o, s / mean_d, w / mean_d, n,
                      S + 1 + (alpha is not None), time.perf_counter() - start, "optimal")


def stationary_metrics(actions: np.ndarray, pmf_row: np.ndarray, m: int,
                       tol: float = 1e-13, max_iter: int = 100_000) -> dict:
    """Exact long-run waste, shortage and on-hand per day of a deterministic stationary policy."""
    tr, ew, es, eh, mean_d = _expected(pmf_row, m)
    S = tr.next_idx.shape[0]
    a = np.asarray(actions, dtype=np.int64)
    nxt = tr.next_idx[np.arange(S), a]                      # (S, D)
    pmf_row = np.asarray(pmf_row, float)
    P = sparse.csr_matrix((np.tile(pmf_row, S), (np.repeat(np.arange(S), len(pmf_row)), nxt.ravel())),
                          shape=(S, S))
    pi = np.zeros(S)
    pi[0] = 1.0
    for _ in range(max_iter):
        new = P.T @ pi
        if np.abs(new - pi).sum() < tol:
            pi = new
            break
        pi = new
    sel = np.arange(S), a
    w, s, o = float(pi @ ew[sel]), float(pi @ es[sel]), float(pi @ eh[sel])
    return {"waste": w, "shortage": s, "onhand": o, "waste_rate": w / mean_d,
            "shortage_rate": s / mean_d, "mean_demand": mean_d}
