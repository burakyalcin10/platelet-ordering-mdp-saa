import dataclasses
import json

import numpy as np
import pandas as pd

from experiments import exp_data, exp_gap
from experiments.config import get_config


def test_quick_gap_and_data_run(tmp_path):
    cfg = get_config(quick=True, out_dir=tmp_path)
    exp_data.run(cfg)
    exp_gap.run(cfg)
    summary = json.loads((tmp_path / "data_summary.json").read_text())
    assert round(summary["hospital"]["2016-2018"]["waste_rate"], 4) == 0.1168
    assert "hardware" in summary
    assert summary["hardware"]["cpu_name"].strip()               # readable name, not only a CPU family code
    gap = pd.read_csv(tmp_path / "gap.csv")
    assert set(gap.m) == set(cfg.GAP_M_LIST)
    assert len(gap) == len(cfg.P_GRID) * len(cfg.GAP_M_LIST)
    assert not gap.hit_bound.any()
    assert ((gap.j_dp_sim - gap.g_dp).abs() < 3 * gap.j_dp_sim_se + 1e-3).all()


def test_scaling_counts(tmp_path):
    from experiments import scaling
    cfg = get_config(quick=True, out_dir=tmp_path)
    scaling.run(cfg, m_list=[2])
    sc = pd.read_csv(tmp_path / "scaling.csv").set_index("m")
    n2 = sc.loc[2, "n_states"]                              # m = 2: x_1 = 0..dmax
    assert sc.loc[2, "status"] == "solved"
    assert sc.loc[2, "n_state_actions"] == n2 * (n2 + 1) // 2   # x_1 + q <= dmax
    assert (sc.loc[5, "status"], sc.loc[5, "n_states"]) == ("count_only", scaling.pruned_counts(5, n2 - 1)[0])
    assert sc.loc[6, "n_state_actions"] == scaling.pruned_counts(6, n2 - 1)[1]
    assert scaling.pruned_counts(3, n2 - 1) == (n2 * (n2 + 1) // 2, n2 * (n2 + 1) * (n2 + 2) // 6)


def test_quick_lp_frontier(tmp_path):
    from experiments import exp_lp
    cfg = get_config(quick=True, out_dir=tmp_path)
    exp_lp.run(cfg, m=2, n_alpha=3)
    fr = pd.read_csv(tmp_path / "lp_frontier.csv")
    dp = fr[fr.source == "dp_penalty"]
    lp = fr[fr.source == "lp_constrained"]
    assert len(dp) == len(cfg.P_GRID) and len(lp) == 3
    assert (lp.shortage_rate <= lp.param + 1e-8).all()


def test_quick_walkforward_and_matched(tmp_path, monkeypatch):
    from experiments import exp_matched, exp_walkforward
    fitted_on = []
    orig = exp_walkforward.fit_window
    monkeypatch.setattr(exp_walkforward, "fit_window", lambda df, y: fitted_on.append(set((w := orig(df, y)).year)) or w)
    cfg = get_config(quick=True, out_dir=tmp_path, TEST_YEARS=(2016,), M_LIST=(3,))
    exp_walkforward.run(cfg)
    assert fitted_on == [{2015}]                            # every family uses the one 2015 fit
    exp_matched.run(cfg)
    wf = pd.read_csv(tmp_path / "walkforward.csv")
    assert set(wf.family) == {"OPT-DP", "BS-WD", "BS-WD-L", "RULE", "TEXTBOOK"}
    bs, bsl = wf[wf.family == "BS-WD"], wf[wf.family == "BS-WD-L"]
    assert list(bs.levels) == list(bsl.levels)              # BS-WD-L rescales the BS-WD levels, no fit of its own
    assert (wf.waste >= 0).all() and (wf.shortage >= 0).all()
    assert (wf.demand == wf.demand.iloc[0]).all()          # every policy saw the same 2016 demand
    md = pd.read_csv(tmp_path / "matched_diffs.csv")
    assert {(a, b) for a, b in zip(md.a, md.b)} == {("BS-WD", "RULE"), ("BS-WD", "TEXTBOOK"), ("OPT-DP", "BS-WD"),
                                                    ("BS-WD-L", "BS-WD"), ("BS-WD-L", "RULE")}
    by = pd.read_csv(tmp_path / "matched_by_year.csv")
    assert set(by.year) == {2016}
    pooled = pd.read_csv(tmp_path / "matched.csv")         # one test year: pooled == that year
    both = pooled.merge(by, on=["m", "alpha", "family"], suffixes=("_pool", "_year"))
    assert len(both) == len(pooled)
    assert np.allclose(both.waste_at_alpha_pool, both.waste_at_alpha_year, equal_nan=True)

    from experiments import exp_validation              # validation years and windows, on the same quick run
    seen = []
    monkeypatch.setattr(exp_validation, "fit_window", lambda df, y: seen.append((y, set((w := orig(df, y)).year))) or w)
    monkeypatch.setattr(exp_walkforward, "fit_window", orig)
    exp_validation.run(dataclasses.replace(cfg, VALID_YEARS=(2014,), SCALE_WINDOWS=(7, cfg.SCALE_WINDOW)))
    assert all(years == {y - 1} for y, years in seen) and {y for y, _ in seen} == {2014, 2016}
    va = pd.read_csv(tmp_path / "validation.csv")
    assert set(va.split) == {"validation", "test"} and set(va[va.split == "validation"].year) == {2014}
    test = va[va.split == "test"]
    for fam, window in (("BS-WD", 0), ("BS-WD-L", cfg.SCALE_WINDOW)):   # repeats the walk-forward rows exactly
        mine = test[(test.family == fam) & (test.window == window)].sort_values("param")
        theirs = wf[wf.family == fam].sort_values("param")
        assert np.array_equal(mine[["waste", "shortage"]].to_numpy(), theirs[["waste", "shortage"]].to_numpy())
    assert len(va[va.family == "BS-WD-L"]) == 2 * len(va[va.family == "BS-WD"])


def test_opt_dp_for_every_shelf_life(tmp_path):
    """The exact policy is fitted and replayed for each m in M_LIST, not only the base case."""
    from experiments import exp_walkforward
    cfg = get_config(quick=True, out_dir=tmp_path, TEST_YEARS=(2016,), M_LIST=(2, 3))
    exp_walkforward.run(cfg, families=("OPT-DP",))
    wf = pd.read_csv(tmp_path / "walkforward.csv")
    assert set(wf.m) == {2, 3}
    assert (wf.groupby("m").size() == len(cfg.P_GRID)).all()


def test_walkforward_uses_only_previous_year(tmp_path, monkeypatch):
    from experiments import exp_walkforward
    seen = []
    orig = exp_walkforward.fit_window

    def spy(df, year):
        w = orig(df, year)
        seen.append((year, set(w.year)))
        return w

    monkeypatch.setattr(exp_walkforward, "fit_window", spy)
    cfg = get_config(quick=True, out_dir=tmp_path, TEST_YEARS=(2016, 2017), M_LIST=(3,))
    exp_walkforward.run(cfg, families=("TEXTBOOK",))
    assert [y for y, _ in seen] == [2016, 2017]
    assert all(years == {y - 1} for y, years in seen)


def test_matched_finds_params_whose_text_changes_in_csv(tmp_path, monkeypatch):
    """A grid value like geomspace(0.25, 64, 12)[9] does not survive the CSV round trip digit for digit."""
    import numpy as np

    from experiments import exp_matched, exp_walkforward
    from perishable.policies import BaseStock
    awkward = float(np.geomspace(0.25, 64, 12)[9])

    def fake(cfg, families, fit, m, year):
        for fam in ("BS-WD", "RULE"):
            for k, level in enumerate((12, 16, 22)):
                yield fam, awkward * (k + 1) / 3, BaseStock(level + (fam == "RULE")), ""

    monkeypatch.setattr(exp_walkforward, "_policies", fake)
    cfg = get_config(quick=True, out_dir=tmp_path, TEST_YEARS=(2016,), M_LIST=(3,), N_BOOT=20)
    exp_walkforward.run(cfg)
    exp_matched.run(cfg)                                   # KeyError before the fix
    md = pd.read_csv(tmp_path / "matched_diffs.csv")
    assert set(md.a) == {"BS-WD"} and set(md.b) == {"RULE"}


def test_quick_reproduce_creates_outputs(tmp_path):
    import re

    import reproduce
    reproduce.main(["--quick", "--out", str(tmp_path)])
    for name in ("fig_data", "fig_frontier", "fig_scaling", "fig_lp", "graphical_abstract"):
        assert (tmp_path / "figures" / f"{name}.pdf").exists(), name
        assert (tmp_path / "figures" / f"{name}.png").exists(), name
    macros = (tmp_path / "paper" / "macros.tex").read_text()
    assert r"\newcommand{\HospWasteTest}" in macros
    names = re.findall(r"\\newcommand\{\\(\w+)\}", macros)
    assert names and all(n.isalpha() for n in names)       # TeX control words cannot hold digits
    assert r"\BSWDvsRuleDiffAlphaHosp}" in macros
    assert (tmp_path / "paper" / "table_matched.tex").exists()
    assert (tmp_path / "paper" / "table_gap.tex").exists()
    from matplotlib.image import imread
    h, w = imread(tmp_path / "figures" / "graphical_abstract.png").shape[:2]
    assert (w, h) == (1600, 800)


def test_paper_uses_only_defined_macros():
    """Every number macro in paper/main.tex is defined in the generated paper/macros.tex."""
    import re

    import pytest

    from experiments.config import ROOT
    gen = ROOT / "paper" / "macros.tex"
    if not gen.exists():
        pytest.skip("paper/macros.tex not generated yet (python reproduce.py)")
    tex = (ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    used = set(re.findall(r"\\([A-Z][A-Za-z]+)", tex))
    builtin = {"Bigl", "Bigr", "E", "IEEEauthorblockA", "IEEEauthorblockN", "IEEEPARstart", "Pr", "LaTeX"}
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", gen.read_text()))
    missing = sorted(used - builtin - defined)
    assert not missing, missing


def test_macros_for_longest_step_and_largest_dp_difference(tmp_path):
    """Run-time sentence and the m = 4 OPT-DP vs BS-WD bound come from results/, not from typed text."""
    import re
    import shutil

    from experiments import make_macros
    from experiments.config import ROOT
    for f in (ROOT / "results").glob("*"):
        if f.suffix in (".csv", ".json"):
            shutil.copy(f, tmp_path / f.name)
    make_macros.run(get_config(out_dir=tmp_path))
    mac = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}", (tmp_path / "paper" / "macros.tex").read_text()))
    times = json.loads((tmp_path / "runtimes.json").read_text())
    assert mac["RuntimeLongestStep"] == max(times, key=times.get)
    assert mac["RuntimeLongestShare"] == f"{round(100 * max(times.values()) / sum(times.values()))}\\%"
    dd = pd.read_csv(tmp_path / "matched_diffs.csv")
    big = 100 * dd[(dd.a == "OPT-DP") & (dd.b == "BS-WD") & (dd.m == 4)]["diff"].abs().max()
    assert mac["OptDPvsBSWDMaxAbsDiffMFour"] == f"{big:.{3 if big < 0.005 else 2}f}"
    gap = pd.read_csv(tmp_path / "gap.csv")                       # base-case macros use m = 3 rows only
    assert mac["GapBSWDMax"] == f"{gap[gap.m == 3].gap_bswd_crn_pct.max():.1f}"
    assert mac["GapBSWDMaxAll"] == f"{gap.gap_bswd_crn_pct.max():.1f}"
    for m, word in ((2, "Two"), (4, "Four")):
        assert mac[f"GapBSWDMaxM{word}"] == f"{gap[gap.m == m].gap_bswd_crn_pct.max():.1f}"
    table = (tmp_path / "paper" / "table_gap.tex").read_text()
    assert all(f"$m={m}$" in table for m in sorted(set(gap.m)))
    ld = dd[(dd.a == "BS-WD-L") & (dd.b == "BS-WD")]                 # BS-WD-L counts and split come from results/
    assert mac["BSWDLvsBSWDSigCount"] == make_macros.WORDS[int((ld.hi < 0).sum())]
    assert abs(float(mac["BSWDLBetweenAlphaOne"]) + float(mac["BSWDLWithinAlphaOne"].replace("$-$", "-"))
               - float(mac["BSWDLGainAlphaOne"])) <= 0.011                  # the two parts add up, up to rounding
    cfg = get_config()
    assert mac["TestWindowCells"] == str(len(cfg.SCALE_WINDOWS) * len(cfg.M_LIST) * len(cfg.ALPHAS_FIXED))


def test_gap_rows_of_one_shelf_life_do_not_depend_on_the_others(tmp_path):
    """Adding shelf lives to the gap experiment must leave the base-case rows exactly as they were."""
    from experiments import exp_gap
    timing = ["dp_seconds"]
    one = get_config(quick=True, out_dir=tmp_path / "one", GAP_M_LIST=(3,))
    two = get_config(quick=True, out_dir=tmp_path / "two", GAP_M_LIST=(2, 3))
    exp_gap.run(one)
    exp_gap.run(two)
    a = pd.read_csv(tmp_path / "one" / "gap.csv").drop(columns=timing).reset_index(drop=True)
    b = pd.read_csv(tmp_path / "two" / "gap.csv")
    b = b[b.m == 3].drop(columns=timing).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
