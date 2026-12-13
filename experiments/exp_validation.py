"""BS-WD-L before and after the test: the validation years it was checked on, and its window.

Validation years (2013-2015): BS-WD is fitted on year Y-1 exactly as in the walk-forward test and
replayed on year Y, unscaled and rescaled with each window. The 28-day window was set before these
runs; the other windows were added after the test years had been replayed, to show how much the
choice matters. Test years (2016-2018): the BS-WD levels stored by the walk-forward step are
rescaled with each window, without refitting; the 28-day rows repeat the walk-forward BS-WD-L rows.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.config import Config, cli_config
from experiments.exp_walkforward import _policies
from perishable.data import load_aachen
from perishable.evaluate import fit_window, replay
from perishable.policies import ScaledWeekdayBaseStock, WeekdayBaseStock

FIELDS = ("demand", "waste", "shortage")


def _row(split, year, m, family, param, window, levels, res) -> dict:
    return {"split": split, "year": year, "m": m, "family": family, "param": param, "window": window,
            "levels": levels, **{f: float(res.daily[f][0].sum()) for f in FIELDS}}


def _scaled(cfg: Config, df, split, year, m, p, S, base, levels):
    for w in cfg.SCALE_WINDOWS:
        res = replay(ScaledWeekdayBaseStock(S, base, w), df, year, m, cfg.WARMUP)
        yield _row(split, year, m, "BS-WD-L", p, w, levels, res)


def run(cfg: Config) -> None:
    df = load_aachen()
    rows = []
    for year in cfg.VALID_YEARS:
        fit = fit_window(df, year)
        base = float(fit.demand.mean())
        for m in cfg.M_LIST:
            for _, p, pol, levels in _policies(cfg, ("BS-WD",), fit, m, year):
                rows.append(_row("validation", year, m, "BS-WD", p, 0, levels, replay(pol, df, year, m, cfg.WARMUP)))
                rows.extend(_scaled(cfg, df, "validation", year, m, p, pol.S, base, levels))
    wf = pd.read_csv(cfg.out_dir / "walkforward.csv")
    for r in wf[wf.family == "BS-WD"].itertuples():
        S = np.array([int(v) for v in r.levels.split("-")])
        fit = fit_window(df, r.year)
        res = replay(WeekdayBaseStock(S), df, r.year, r.m, cfg.WARMUP)
        rows.append(_row("test", r.year, r.m, "BS-WD", r.param, 0, r.levels, res))
        rows.extend(_scaled(cfg, df, "test", r.year, r.m, r.param, S, float(fit.demand.mean()), r.levels))
    pd.DataFrame(rows).to_csv(cfg.out_dir / "validation.csv", index=False)


if __name__ == "__main__":
    run(cli_config())
