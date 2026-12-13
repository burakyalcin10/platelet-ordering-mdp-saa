"""Walk-forward test: fit on year Y-1 only, replay on the real demand of year Y."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from experiments.config import Config, cli_config, rng
from perishable.data import load_aachen
from perishable.demand import fit_weekday, pmf_table, sample_paths
from perishable.dp import DPPolicy, solve_rvi
from perishable.evaluate import fit_window, replay
from perishable.policies import Rule, ScaledWeekdayBaseStock, WeekdayBaseStock, textbook_policy
from perishable.saa import optimize_base_stock, optimize_weekday_base_stock

FAMILIES = ("OPT-DP", "BS-WD", "BS-WD-L", "RULE", "TEXTBOOK")
FIELDS = ("demand", "waste", "shortage", "onhand")


def _policies(cfg: Config, families, fit, m: int, year: int):
    wd = fit_weekday(fit.demand.values, fit.weekday.values)
    pmf = pmf_table(wd)
    dmax = pmf.shape[1] - 1
    if "OPT-DP" in families:                    # exact for every m in M_LIST since the pruned DP (m = 4: seconds)
        for p in cfg.P_GRID:
            sol = solve_rvi(pmf, m=m, p=p, h=cfg.H)
            assert not sol.hit_bound, f"DP order bound hit (year {year}, p {p})"
            assert sol.status == "solved", f"DP did not converge (year {year}, p {p}): {sol.status}"
            pol = DPPolicy(sol, m)
            pol.fit_cost = {"fit_seconds": sol.seconds, "fit_iterations": sol.cycles}
            yield "OPT-DP", p, pol, ""
    if "BS-WD" in families or "BS-WD-L" in families:
        paths = sample_paths(wd, 0, cfg.N_PATHS, cfg.WARMUP + cfg.HORIZON, rng(cfg, year, m))
        ev = dict(start_weekday=0, m=m, warmup=cfg.WARMUP, h=cfg.H)
        levels = {}
        for p in cfg.P_GRID:
            t0 = time.perf_counter()
            s0, _ = optimize_base_stock(paths, p=p, s_max=dmax, **ev)
            S, _, n_evals = optimize_weekday_base_stock(paths, p=p, s_init=s0, s_max=dmax, **ev)
            levels[p] = S
            pol = WeekdayBaseStock(S)
            pol.fit_cost = {"fit_seconds": time.perf_counter() - t0, "fit_iterations": n_evals}
            if "BS-WD" in families:
                yield "BS-WD", p, pol, "-".join(str(int(v)) for v in S)
        if "BS-WD-L" in families:               # the same levels, rescaled online by recent demand: no extra fit
            for p, S in levels.items():
                yield "BS-WD-L", p, ScaledWeekdayBaseStock(S, float(fit.demand.mean()), cfg.SCALE_WINDOW), \
                    "-".join(str(int(v)) for v in S)
    if "RULE" in families:
        for k in cfg.K_GRID:
            yield "RULE", k, Rule(k, float(fit.demand.mean())), ""
    if "TEXTBOOK" in families:
        for z in cfg.Z_GRID:
            pol = textbook_policy(wd, z)
            yield "TEXTBOOK", z, pol, "-".join(str(int(v)) for v in pol.S)


def run(cfg: Config, families=FAMILIES) -> None:
    df = load_aachen()
    rows, daily = [], {}
    for year in cfg.TEST_YEARS:
        fit = fit_window(df, year)
        for m in cfg.M_LIST:
            for fam, param, pol, levels in _policies(cfg, families, fit, m, year):
                res = replay(pol, df, year, m, cfg.WARMUP)
                tot = {f: float(res.daily[f][0].sum()) for f in FIELDS}
                key = f"{fam}|{m}|{param!r}|{year}"     # exact text; a float read back from CSV may differ
                rows.append({"year": year, "m": m, "family": fam, "param": param, **tot,
                             "waste_rate": tot["waste"] / tot["demand"],
                             "shortage_rate": tot["shortage"] / tot["demand"], "levels": levels, "key": key,
                             **getattr(pol, "fit_cost", {})})   # DP: seconds, sweeps; BS-WD: seconds, evaluations
                for f in FIELDS:
                    daily[f"{key}|{f}"] = res.daily[f][0]
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(cfg.out_dir / "walkforward.csv", index=False)
    np.savez_compressed(cfg.out_dir / "walkforward_daily.npz", **daily)


if __name__ == "__main__":
    run(cli_config())
