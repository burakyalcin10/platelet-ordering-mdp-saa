"""Penalty sweep (DP) versus the constrained LP on the pooled 2015 demand (stationary instance)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.config import Config, cli_config
from perishable.data import load_aachen, year_frame
from perishable.demand import fit_weekday, pmf_table, pooled
from perishable.dp import solve_rvi
from perishable.lp import solve_lp, stationary_metrics


def run(cfg: Config, m: int | None = None, n_alpha: int = 8) -> None:
    m = cfg.M_BASE if m is None else m
    fit = year_frame(load_aachen(), cfg.GAP_FIT_YEAR)
    pmf = pmf_table(pooled(fit_weekday(fit.demand.values, fit.weekday.values)))[0]
    rows = []
    for p in cfg.P_GRID:
        sol = solve_rvi(pmf[None, :], m=m, p=p, h=cfg.H)
        st = stationary_metrics(sol.actions[0], pmf, m)
        rows.append({"source": "dp_penalty", "param": p, "shortage_rate": st["shortage_rate"],
                     "waste_rate": st["waste_rate"], "objective": st["waste"] + cfg.H * st["onhand"],
                     "seconds": sol.seconds, "n_vars": sol.n_pairs, "n_cons": np.nan})   # state-order pairs, as the LP
    s = np.array([r["shortage_rate"] for r in rows])
    for alpha in np.linspace(s.min(), s.max(), n_alpha):
        lp = solve_lp(pmf, m=m, h=cfg.H, alpha=float(alpha))
        rows.append({"source": "lp_constrained", "param": float(alpha), "shortage_rate": lp.shortage_rate,
                     "waste_rate": lp.waste_rate, "objective": lp.objective, "seconds": lp.seconds,
                     "n_vars": lp.n_vars, "n_cons": lp.n_cons})
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(m=m).to_csv(cfg.out_dir / "lp_frontier.csv", index=False)


if __name__ == "__main__":
    run(cli_config())
