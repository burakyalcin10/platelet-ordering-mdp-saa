"""Optimality gap of BS and BS-WD against the exact DP (2015 fit, every m in GAP_M_LIST).

In-sample = the N_PATHS paths the SAA search used; out-of-sample = N_EVAL fresh paths. The same
demand paths serve every shelf life, so adding an m leaves the rows of the others unchanged.
The DP policy is simulated on the out-of-sample paths to verify the DP value g*.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.config import Config, cli_config, rng
from perishable.data import load_aachen, year_frame
from perishable.demand import fit_weekday, pmf_table, sample_paths
from perishable.dp import DPPolicy, solve_rvi
from perishable.policies import BaseStock, WeekdayBaseStock
from perishable.saa import evaluate, optimize_base_stock, optimize_weekday_base_stock
from perishable.sim import mean_cost, simulate


def run(cfg: Config) -> None:
    T = cfg.WARMUP + cfg.HORIZON
    fit = year_frame(load_aachen(), cfg.GAP_FIT_YEAR)
    wd = fit_weekday(fit.demand.values, fit.weekday.values)
    pmf = pmf_table(wd)
    dmax = pmf.shape[1] - 1
    paths_in = sample_paths(wd, 0, cfg.N_PATHS, T, rng(cfg, cfg.GAP_FIT_YEAR, 0))
    paths_out = sample_paths(wd, 0, cfg.N_EVAL, T, rng(cfg, cfg.GAP_FIT_YEAR, 1))
    rows = []
    for m in cfg.GAP_M_LIST:
        rows += _rows_for(cfg, m, pmf, dmax, paths_in, paths_out)
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cfg.out_dir / "gap.csv", index=False)


def _rows_for(cfg: Config, m: int, pmf, dmax: int, paths_in, paths_out) -> list[dict]:
    ev = dict(start_weekday=0, m=m, warmup=cfg.WARMUP, h=cfg.H)
    rows = []
    for p in cfg.P_GRID:
        sol = solve_rvi(pmf, m=m, p=p, h=cfg.H)
        c = mean_cost(simulate(DPPolicy(sol, m), paths_out, 0, m, cfg.WARMUP), p, cfg.H)
        c_in = mean_cost(simulate(DPPolicy(sol, m), paths_in, 0, m, cfg.WARMUP), p, cfg.H)
        s_bs, j_bs_in = optimize_base_stock(paths_in, p=p, s_max=dmax, **ev)
        j_bs_out = evaluate(BaseStock(s_bs), paths_out, p=p, **ev)
        s_wd, j_wd_in, _ = optimize_weekday_base_stock(paths_in, p=p, s_init=s_bs, s_max=dmax, **ev)
        c_wd = mean_cost(simulate(WeekdayBaseStock(s_wd), paths_out, 0, m, cfg.WARMUP), p, cfg.H)
        j_wd_out = float(c_wd.mean())
        paired = c_wd - c                      # same paths (CRN): BS-WD minus DP policy
        rows.append({
            "m": m, "p": p, "g_dp": sol.g, "j_dp_sim": c.mean(), "j_dp_sim_se": c.std(ddof=1) / np.sqrt(len(c)),
            "j_bs_in": j_bs_in, "j_bs_out": j_bs_out, "j_bswd_in": j_wd_in, "j_bswd_out": j_wd_out,
            "gap_bs_pct": 100 * (j_bs_out - sol.g) / sol.g, "gap_bswd_pct": 100 * (j_wd_out - sol.g) / sol.g,
            "j_dp_in": c_in.mean(),
            "gap_bswd_in_pct": 100 * (j_wd_in - c_in.mean()) / c_in.mean(),
            "gap_bswd_crn_pct": 100 * paired.mean() / c.mean(),
            "gap_bswd_crn_se_pct": 100 * paired.std(ddof=1) / np.sqrt(len(paired)) / c.mean(),
            "S_bs": s_bs, "S_bswd": "-".join(str(int(v)) for v in s_wd),
            "dp_seconds": sol.seconds, "dp_states": sol.n_states * pmf.shape[0], "hit_bound": sol.hit_bound,
            "dp_cycles": sol.cycles, "dp_status": sol.status,
        })
    return rows


if __name__ == "__main__":
    run(cli_config())
