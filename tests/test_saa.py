import numpy as np

from perishable.policies import BaseStock
from perishable.saa import evaluate, optimize_base_stock, optimize_weekday_base_stock

PATTERN = [3, 5, 7, 9, 11, 2, 1]


def _nb_paths(seed=0):
    return np.random.default_rng(seed).negative_binomial(8, 0.4, size=(60, 200))


def test_evaluate_is_deterministic_under_crn():
    paths = _nb_paths()
    a = evaluate(BaseStock(14), paths, 0, m=3, warmup=20, p=4.0, h=0.01)
    b = evaluate(BaseStock(14), paths, 0, m=3, warmup=20, p=4.0, h=0.01)
    assert a == b


def test_base_stock_deterministic_demand():
    paths = np.full((5, 60), 6)
    S, J = optimize_base_stock(paths, 0, m=2, warmup=5, p=4.0, h=0.01, s_max=20)
    assert S == 6 and abs(J) < 1e-12


def test_base_stock_matches_single_evaluations():
    paths = _nb_paths(1)
    S, J = optimize_base_stock(paths, 0, m=3, warmup=20, p=4.0, h=0.01, s_max=40)
    singles = [evaluate(BaseStock(s), paths, 0, 3, 20, 4.0, 0.01) for s in range(41)]
    assert S == int(np.argmin(singles)) and np.isclose(J, min(singles))


def test_weekday_search_recovers_pattern():
    paths = np.tile(PATTERN, 12)[None, :].repeat(3, axis=0)
    S, J, n = optimize_weekday_base_stock(paths, 0, m=2, warmup=7, p=4.0, h=0.01,
                                          s_init=6, s_max=20)
    assert list(S) == PATTERN and abs(J) < 1e-12 and n > 0


def test_weekday_never_worse_than_start():
    paths = _nb_paths(2)
    S0, _ = optimize_base_stock(paths, 0, m=3, warmup=20, p=4.0, h=0.01, s_max=40)
    S, J, _ = optimize_weekday_base_stock(paths, 0, m=3, warmup=20, p=4.0, h=0.01,
                                          s_init=S0, s_max=40)
    assert J <= evaluate(BaseStock(S0), paths, 0, 3, 20, 4.0, 0.01) + 1e-12
