import json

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
    gap = pd.read_csv(tmp_path / "gap.csv")
    assert len(gap) == 4
    assert not gap.hit_bound.any()
    assert ((gap.j_dp_sim - gap.g_dp).abs() < 3 * gap.j_dp_sim_se + 1e-3).all()


def test_scaling_counts(tmp_path):
    from experiments import scaling
    cfg = get_config(quick=True, out_dir=tmp_path)
    scaling.run(cfg, m_list=[2])
    sc = pd.read_csv(tmp_path / "scaling.csv").set_index("m")
    n2 = sc.loc[2, "n_states"]
    assert sc.loc[2, "status"] == "solved"
    assert sc.loc[5, "status"] == "count_only" and sc.loc[5, "n_states"] == n2 ** 4
    assert sc.loc[6, "n_states"] == n2 ** 5
    assert sc.loc[2, "n_state_actions"] == n2 * n2


def test_quick_lp_frontier(tmp_path):
    from experiments import exp_lp
    cfg = get_config(quick=True, out_dir=tmp_path)
    exp_lp.run(cfg, m=2, n_alpha=3)
    fr = pd.read_csv(tmp_path / "lp_frontier.csv")
    dp = fr[fr.source == "dp_penalty"]
    lp = fr[fr.source == "lp_constrained"]
    assert len(dp) == len(cfg.P_GRID) and len(lp) == 3
    assert (lp.shortage_rate <= lp.param + 1e-8).all()
