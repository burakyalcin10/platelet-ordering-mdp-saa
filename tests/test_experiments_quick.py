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
