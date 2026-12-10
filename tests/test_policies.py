import numpy as np

from perishable.demand import WeekdayDemand
from perishable.policies import BaseStock, WeekdayBaseStock, textbook_policy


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
