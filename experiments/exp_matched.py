"""Matched-service comparison on the pooled test years (the main criterion of the paper)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.config import Config, cli_config
from perishable.data import hospital_rates, load_aachen
from perishable.evaluate import bootstrap_diff, frontier_value

PAIRS = (("BS-WD", "RULE"), ("BS-WD", "TEXTBOOK"), ("OPT-DP", "BS-WD"), ("BS-WD-L", "BS-WD"), ("BS-WD-L", "RULE"))


def load_daily(cfg: Config) -> dict:
    """{(family, m): {param: {field: days of all test years concatenated}}}"""
    wf = pd.read_csv(cfg.out_dir / "walkforward.csv")
    npz = np.load(cfg.out_dir / "walkforward_daily.npz")
    out: dict = {}
    for (fam, m, param), g in wf.groupby(["family", "m", "param"], sort=True):
        keys = g.set_index("year").key                     # archive keys written by exp_walkforward
        out.setdefault((fam, int(m)), {})[float(param)] = {
            f: np.concatenate([npz[f"{keys[y]}|{f}"] for y in cfg.TEST_YEARS])
            for f in ("waste", "shortage", "demand")}
    return out


def alphas(cfg: Config) -> list[float]:
    hosp = hospital_rates(load_aachen(), cfg.TEST_YEARS)["shortage_rate"]
    return [*cfg.ALPHAS_FIXED, hosp]


def run(cfg: Config) -> None:
    daily = load_daily(cfg)
    rows, diffs = [], []
    for (fam, m), fam_daily in sorted(daily.items()):
        s = [v["shortage"].sum() / v["demand"].sum() for v in fam_daily.values()]
        w = [v["waste"].sum() / v["demand"].sum() for v in fam_daily.values()]
        for a in alphas(cfg):
            rows.append({"m": m, "alpha": a, "family": fam, "waste_at_alpha": frontier_value(s, w, a)})
    for a_fam, b_fam in PAIRS:
        for m in sorted({m for (_, m) in daily}):
            if (a_fam, m) not in daily or (b_fam, m) not in daily:
                continue
            for a in alphas(cfg):
                d, lo, hi = bootstrap_diff(daily[(a_fam, m)], daily[(b_fam, m)], a, seed=cfg.SEED,
                                           n_boot=cfg.N_BOOT, block=cfg.BLOCK)
                diffs.append({"m": m, "alpha": a, "a": a_fam, "b": b_fam, "diff": d, "lo": lo, "hi": hi})
    pd.DataFrame(rows).to_csv(cfg.out_dir / "matched.csv", index=False)
    pd.DataFrame(diffs).to_csv(cfg.out_dir / "matched_diffs.csv", index=False)
    by_year(cfg).to_csv(cfg.out_dir / "matched_by_year.csv", index=False)


def by_year(cfg: Config) -> pd.DataFrame:
    """Waste at each shortage target on every test year alone: shows which year a pooled difference comes from."""
    wf = pd.read_csv(cfg.out_dir / "walkforward.csv")
    rows = []
    for (fam, m, year), g in wf.groupby(["family", "m", "year"], sort=True):
        for a in alphas(cfg):
            rows.append({"m": int(m), "year": int(year), "alpha": a, "family": fam,
                         "waste_at_alpha": frontier_value(g.shortage_rate.to_numpy(), g.waste_rate.to_numpy(), a)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    run(cli_config())
