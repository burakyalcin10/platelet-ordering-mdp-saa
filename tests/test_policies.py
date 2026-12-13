import numpy as np
import pytest

from perishable.demand import WeekdayDemand
from perishable.policies import BaseStock, ScaledWeekdayBaseStock, WeekdayBaseStock, textbook_policy
from perishable.sim import simulate


def test_base_stock_orders_up_to_level():
    x = np.array([[2, 3], [10, 10]])
    assert list(BaseStock(8).order(x, 0, np.zeros((2, 0)))) == [3, 0]


def test_weekday_base_stock_uses_next_weekday():
    pol = WeekdayBaseStock([1, 2, 3, 4, 5, 6, 7])
    x = np.zeros((1, 2), dtype=int)
    assert pol.order(x, 3, np.zeros((1, 0)))[0] == 4


def test_textbook_policy_levels():
    pol = textbook_policy(WeekdayDemand(np.full(7, 10.0), np.full(7, 4.0)), z=1.0)
    assert list(pol.S) == [12] * 7
    low = textbook_policy(WeekdayDemand(np.full(7, 1.0), np.full(7, 4.0)), z=-3.0)
    assert list(low.S) == [0] * 7


LEVELS = [12, 14, 15, 14, 13, 7, 6]


def _feed(pol, days):
    """Call the policy as simulate does: first with no history, then once per day with the newest day last."""
    x = np.zeros((days.shape[0], 2), dtype=np.int64)
    pol.order(x, 0, days[:, :0])
    out = None
    for t in range(days.shape[1]):
        out = pol.order(x, (t + 1) % 7, days[:, max(0, t - 6):t + 1])
    return out


def test_scaled_weekday_equals_weekday_when_demand_stays_at_base():
    demand = np.full((2, 120), 10, dtype=np.int64)
    a = simulate(ScaledWeekdayBaseStock(LEVELS, base=10.0), demand, 0, 3, 28)
    b = simulate(WeekdayBaseStock(LEVELS), demand, 0, 3, 28)
    for f in ("waste", "shortage", "onhand"):
        assert np.array_equal(getattr(a, f), getattr(b, f))


def test_scaled_weekday_follows_a_doubled_demand_level():
    days = np.full((1, 40), 20, dtype=np.int64)          # twice the fitting year's mean of 10
    q = _feed(ScaledWeekdayBaseStock(LEVELS, base=10.0, window=28), days)
    assert q[0] == 2 * LEVELS[40 % 7]


def test_scaled_weekday_uses_only_the_window_and_each_path_alone():
    days = np.vstack([np.r_[np.full(30, 100), np.full(28, 10)],     # an old spike outside the window
                      np.full(58, 5)])                              # another path at half the base
    q = _feed(ScaledWeekdayBaseStock(LEVELS, base=10.0, window=28), days)
    w = 58 % 7
    assert q[0] == LEVELS[w] and q[1] == round(LEVELS[w] / 2)


def test_scaled_weekday_starts_afresh_on_every_run():
    pol = ScaledWeekdayBaseStock(LEVELS, base=10.0)
    rng = np.random.default_rng(1)
    demand = rng.poisson(12, size=(3, 200))
    first = simulate(pol, demand, 2, 3, 28)
    simulate(pol, rng.poisson(30, size=(5, 50)), 0, 3, 28)          # a different run in between
    again = simulate(pol, demand, 2, 3, 28)
    assert np.array_equal(first.waste, again.waste) and np.array_equal(first.shortage, again.shortage)


def test_scaled_weekday_rejects_bad_arguments():
    with pytest.raises(ValueError):
        ScaledWeekdayBaseStock([1, 2, 3], base=10.0)
    with pytest.raises(ValueError):
        ScaledWeekdayBaseStock(LEVELS, base=0.0)
