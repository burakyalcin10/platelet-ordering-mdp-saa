import datetime as dt

import numpy as np

from perishable.data import load_aachen
from perishable.evaluate import bootstrap_diff, fit_window, frontier_value, replay, split_pooled_gain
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


def test_bootstrap_pairs_the_same_weeks():
    """A day-to-day shock common to both families cancels only if both get the same resampled weeks."""
    rng, T = np.random.default_rng(0), 364
    shock = rng.gamma(2.0, 2.0, T)

    def fam(extra, e):
        return {float(k): {"demand": np.full(T, 10.0), "shortage": np.full(T, float(k)),
                           "waste": 4.0 - k + extra + e} for k in range(5)}

    _, lo, hi = bootstrap_diff(fam(0.0, shock), fam(1.0, shock), 0.15, seed=1, n_boot=200)
    assert hi - lo < 1e-9
    _, lo2, hi2 = bootstrap_diff(fam(0.0, shock), fam(1.0, rng.permutation(shock)), 0.15, seed=1, n_boot=200)
    assert hi2 - lo2 > 0.01                      # the test can tell: no common shock, wide interval


def _rows(points):
    """points: {param: {year: (shortage rate, waste rate)}} with 100 units of demand per year."""
    import pandas as pd
    return pd.DataFrame([dict(param=p, year=y, demand=100.0, shortage=100 * s, waste=100 * w)
                         for p, ys in points.items() for y, (s, w) in ys.items()])


def test_split_pooled_gain_is_all_allocation_when_new_lies_on_the_reference_frontiers():
    ref = _rows({1: {1: (0.00, 0.10), 2: (0.01, 0.020)},
                 2: {1: (0.02, 0.04), 2: (0.03, 0.005)},
                 3: {1: (0.04, 0.02), 2: (0.05, 0.000)}})
    new = _rows({1: {1: (0.01, 0.07), 2: (0.01, 0.020)},     # every yearly point on ref's yearly frontier
                 2: {1: (0.03, 0.03), 2: (0.02, 0.0125)},
                 3: {1: (0.04, 0.02), 2: (0.03, 0.005)}})
    total, moved, within = split_pooled_gain(ref, new, 0.025)   # new's second penalty: pooled shortage 2.5%
    pooled = lambda d: frontier_value(d.groupby("param").shortage.sum() / 200, d.groupby("param").waste.sum() / 200, 0.025)
    assert np.isclose(total, pooled(ref) - pooled(new))
    assert np.isclose(within, 0.0) and np.isclose(moved, total)


def test_split_pooled_gain_of_a_family_against_itself_is_zero():
    ref = _rows({1: {1: (0.00, 0.10), 2: (0.01, 0.02)}, 2: {1: (0.02, 0.04), 2: (0.03, 0.005)}})
    assert np.allclose(split_pooled_gain(ref, ref, 0.02), 0.0)
    assert all(np.isnan(split_pooled_gain(ref, ref, 0.5)))     # outside the frontier


def test_split_pooled_gain_parts_are_nan_when_new_leaves_the_reference_range():
    ref = _rows({1: {1: (0.00, 0.10), 2: (0.01, 0.02)}, 2: {1: (0.02, 0.04), 2: (0.03, 0.005)}})
    new = _rows({1: {1: (0.00, 0.08), 2: (0.00, 0.03)}, 2: {1: (0.04, 0.01), 2: (0.01, 0.01)}})  # year 1 at 4%
    total, moved, within = split_pooled_gain(ref, new, 0.025)
    assert not np.isnan(total) and np.isnan(moved) and np.isnan(within)
