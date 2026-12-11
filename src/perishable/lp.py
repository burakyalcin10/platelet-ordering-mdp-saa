"""The perishable MDP as a linear program over state-action frequencies (stationary demand).

Variables x(s, q) >= 0 are long-run frequencies of being in state s and ordering q. Balance
constraints make them a stationary distribution; a service constraint E[S] <= alpha * E[D] is
linear in x, so the constrained problem is solved exactly (the optimum may randomize).
The state-order pairs are those of the pruned DP model (``dp.build_model``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from .dp import Transitions, transition_tables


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
    ew, es, eh = (arr @ pmf_row for arr in (tr.waste, tr.shortage, tr.onhand))  # (n,) per pair
    return tr, ew, es, eh, float(np.arange(dmax + 1) @ pmf_row)


def _balance_matrix(tr: Transitions, pmf_row: np.ndarray, chunk_nnz: int = 2_000_000) -> sparse.csc_matrix:
    """Rows 0..S-1: sum_q x(j,q) - sum_{s,q,d} pmf[d] x(s,q) [next(s,q,d) = j]; row S: sum x.

    Built in column chunks with 32-bit indices to keep memory low.
    """
    nxt = tr.next_idx
    n, D = nxt.shape
    S = tr.model.n_states
    own = tr.model.s_idx.astype(np.int32)
    pmf = np.asarray(pmf_row, float)
    step = max(1, chunk_nnz // (D + 2))
    blocks = []
    for k0 in range(0, n, step):
        k = np.arange(k0, min(n, k0 + step), dtype=np.int32)
        local = k - k0
        rows = np.concatenate([own[k], nxt[k].ravel(), np.full(len(k), S, dtype=np.int32)])
        cols = np.concatenate([local, np.repeat(local, D), local])
        vals = np.concatenate([np.ones(len(k)), -np.tile(pmf, len(k)), np.ones(len(k))])
        blocks.append(sparse.csc_matrix((vals, (rows, cols)), shape=(S + 1, len(k))))
    return sparse.hstack(blocks, format="csc")


def solve_lp(pmf_row: np.ndarray, m: int, h: float, p: float | None = None,
             alpha: float | None = None) -> LPSolution:
    start = time.perf_counter()
    tr, ew, es, eh, mean_d = _expected(pmf_row, m)
    S, n = tr.model.n_states, tr.model.n_pairs
    A_eq = _balance_matrix(tr, pmf_row)
    del tr                                     # the tables are the largest arrays; free them before the solve
    b_eq = np.zeros(S + 1)
    b_eq[S] = 1.0
    c = ew + h * eh
    if p is not None:
        c = c + p * es
    A_ub = b_ub = None
    if alpha is not None:
        A_ub = sparse.csr_matrix(es[None, :])
        b_ub = np.array([alpha * mean_d])
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if res.status != 0:
        nan = float("nan")
        return LPSolution(nan, nan, nan, nan, nan, nan, n, S + 1 + (alpha is not None),
                          time.perf_counter() - start, str(res.message))
    x = res.x
    w, s, o = float(ew @ x), float(es @ x), float(eh @ x)
    return LPSolution(float(res.fun), w, s, o, s / mean_d, w / mean_d, n,
                      S + 1 + (alpha is not None), time.perf_counter() - start, "optimal")


def stationary_metrics(actions: np.ndarray, pmf_row: np.ndarray, m: int,
                       tol: float = 1e-13, max_iter: int = 100_000) -> dict:
    """Exact long-run waste, shortage and on-hand per day of a deterministic stationary policy.

    ``actions`` gives the order of every state of the pruned model (as in ``DPSolution.actions``).
    """
    tr, ew, es, eh, mean_d = _expected(pmf_row, m)
    model = tr.model
    S = model.n_states
    a = np.asarray(actions, dtype=np.int64)
    if a.shape != (S,) or (a < 0).any() or (a > model.qmax - model.X.sum(axis=1)).any():
        raise ValueError("actions must give an allowed order for every state of the pruned model")
    pair = model.starts + a                                 # pairs are ordered q = 0, 1, ... per state
    nxt = tr.next_idx[pair]                                 # (S, D)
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
    w, s, o = float(pi @ ew[pair]), float(pi @ es[pair]), float(pi @ eh[pair])
    return {"waste": w, "shortage": s, "onhand": o, "waste_rate": w / mean_d,
            "shortage_rate": s / mean_d, "mean_demand": mean_d}
