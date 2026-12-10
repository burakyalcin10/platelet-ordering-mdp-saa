import datetime as dt

import numpy as np

from perishable.data import load_aachen
from perishable.evaluate import bootstrap_diff, fit_window, frontier_value, replay
from perishable.policies import BaseStock


def test_fit_window_is_previous_year_only():
    w = fit_window(load_aachen(), 2016)
    assert len(w) == 365 and (w.date.dt.year == 2015).all()


class _Recorder(BaseStock):
    def __init__(self, S):
        super().__init__(S)
        self.first = None

    def order(self, x, next_weekday, history):
        if self.first is None:
            self.first = next_weekday
        return super().order(x, next_weekday, history)


def test_replay_length_and_start_weekday():
    pol = _Recorder(20)
    res = replay(pol, load_aachen(), 2016, m=3, warmup=28)
    assert res.days == 366 and res.daily["demand"].shape == (1, 366)
    assert pol.first == dt.date(2015, 12, 4).weekday()
    assert res.demand[0] == load_aachen().query("year == 2016").demand.sum()


def test_frontier_value_inside_and_outside():
    s, w = np.array([0.05, 0.01]), np.array([0.10, 0.20])
    assert np.isclose(frontier_value(s, w, 0.03), 0.15)
    assert np.isnan(frontier_value(s, w, 0.10))
    assert np.isnan(frontier_value(s, w, 0.001))


def _family(extra_waste=0.0, T=364):
    fam = {}
    for k in range(5):
        fam[float(k)] = {"demand": np.full(T, 10.0), "shortage": np.full(T, float(k)),
                         "waste": np.full(T, 4.0 - k + extra_waste)}
    return fam


def test_bootstrap_identical_families_zero():
    a = _family()
    assert bootstrap_diff(a, a, 0.15, seed=1, n_boot=200) == (0.0, 0.0, 0.0)


def test_bootstrap_shift_detected():
    point, lo, hi = bootstrap_diff(_family(), _family(1.0), 0.15, seed=1, n_boot=200)
    assert np.isclose(point, -0.1) and hi < 0 and lo <= point <= hi
