import numpy as np

from perishable.policies import BaseStock, WeekdayBaseStock
from perishable.sim import mean_cost, rates, simulate


class FixedOrders:
    """Orders a fixed sequence (first element before day 0), then zero."""

    def __init__(self, seq):
        self.seq = list(seq)
        self.i = 0

    def order(self, x, next_weekday, history):
        q = self.seq[self.i] if self.i < len(self.seq) else 0
        self.i += 1
        return np.full(x.shape[0], q, dtype=np.int64)


def test_constant_demand_exact_base_stock_no_waste_no_shortage():
    res = simulate(BaseStock(5), np.full((1, 20), 5), 0, m=2, warmup=1)
    assert res.waste[0] == 0 and res.shortage[0] == 0 and res.onhand[0] == 0
    assert res.days == 19 and res.demand[0] == 95


def test_expiry_timing():
    res = simulate(BaseStock(10), np.array([[0, 0, 0, 4]]), 0, m=3, warmup=0, record=True)
    assert list(res.daily["waste"][0]) == [0, 0, 10, 0]
    assert list(res.daily["shortage"][0]) == [0, 0, 0, 0]
    assert res.daily["onhand"][0, 3] == 6


def test_oldest_units_are_used_first():
    # day 0: 5 units arrive (life 3); day 1: 5 more arrive, demand 3 must come from the older lot,
    # so 2 older units expire at the end of day 2 (newest-first issuing would waste 5).
    res = simulate(FixedOrders([5, 5]), np.array([[0, 3, 0, 0]]), 0, m=3, warmup=0, record=True)
    assert list(res.daily["waste"][0]) == [0, 0, 2, 5]


def test_shortage_is_not_backlogged():
    res = simulate(FixedOrders([1, 1]), np.array([[3, 0]]), 0, m=2, warmup=0, record=True)
    assert list(res.daily["shortage"][0]) == [2, 0]
    assert res.used_all[0] == 1 and res.arrived_all[0] == 2


def test_conservation():
    rng = np.random.default_rng(3)
    demand = rng.negative_binomial(5, 0.3, size=(50, 300))
    res = simulate(BaseStock(12), demand, 0, m=3, warmup=20)
    assert np.all(res.arrived_all == res.used_all + res.waste_all + res.final_stock)


def test_weekday_pattern_zero_waste_zero_shortage():
    pattern = [3, 5, 7, 9, 11, 2, 1]
    demand = np.tile(pattern, 10)[None, :]
    res = simulate(WeekdayBaseStock(pattern), demand, 0, m=2, warmup=7)
    assert res.waste[0] == 0 and res.shortage[0] == 0


def test_mean_cost_formula():
    hold = simulate(BaseStock(7), np.full((1, 30), 5), 0, m=2, warmup=2)
    assert np.isclose(mean_cost(hold, p=4.0, h=0.01)[0], 0.02)
    short = simulate(BaseStock(3), np.full((1, 30), 5), 0, m=2, warmup=2)
    assert np.isclose(mean_cost(short, p=4.0, h=0.01)[0], 8.0)
    w, s = rates(short)
    assert np.isclose(w, 0.0) and np.isclose(s, 0.4)
