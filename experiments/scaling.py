"""How the exact DP scales with the shelf life m (pooled 2015 demand, p = 4).

m = 2, 3, 4 are solved (m = 4 takes seconds with the pruned DP); a row for an m that is not solved
in this run is kept from results/scaling.csv. m = 5, 6 are state counts only.
"""
from __future__ import annotations

import argparse
from math import comb
from typing import Sequence

import pandas as pd

from experiments.config import Config, get_config
from perishable.data import load_aachen, year_frame
from perishable.demand import fit_weekday, pmf_table, pooled
from perishable.dp import solve_rvi

P_SCALING = 4.0
COUNT_ONLY = (5, 6)


def pruned_counts(m: int, dmax: int) -> tuple[int, int]:
    """States (sum of m-1 classes <= dmax) and state-order pairs (sum plus order <= dmax) of the pruned DP."""
    return comb(dmax + m - 1, m - 1), comb(dmax + m, m)


def run(cfg: Config, m_list: Sequence[int] = (2, 3, 4), budget_s: float = 1800) -> None:
    fit = year_frame(load_aachen(), cfg.GAP_FIT_YEAR)
    pmf = pmf_table(pooled(fit_weekday(fit.demand.values, fit.weekday.values)))
    dmax = pmf.shape[1] - 1                         # qmax = dmax
    path = cfg.out_dir / "scaling.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["m"])
    rows = {int(r["m"]): r.to_dict() for _, r in old.iterrows() if int(r["m"]) not in COUNT_ONLY}
    for m in m_list:
        sol = solve_rvi(pmf, m=m, p=P_SCALING, h=cfg.H, time_budget_s=budget_s)
        rows[m] = {"m": m, "n_states": sol.n_states, "n_state_actions": sol.n_pairs,
                   "seconds": sol.seconds, "cycles": sol.cycles, "status": sol.status, "g": sol.g}
    for m in COUNT_ONLY:
        n, pairs = pruned_counts(m, dmax)
        rows[m] = {"m": m, "n_states": n, "n_state_actions": pairs, "seconds": float("nan"),
                   "cycles": float("nan"), "status": "count_only", "g": float("nan")}
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([rows[k] for k in sorted(rows)]).to_csv(path, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--m", type=int, nargs="+", default=[2, 3, 4])
    args = ap.parse_args()
    run(get_config(args.quick), m_list=args.m)
