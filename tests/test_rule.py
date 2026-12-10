import numpy as np

from perishable.policies import Rule


def test_full_history():
    q = Rule(2.0, 1.0).order(np.array([[2, 3]]), 0, np.full((1, 7), 10))
    assert q.tolist() == [15]


def test_short_history_uses_available_days():
    q = Rule(1.5, 99.0).order(np.zeros((1, 2), dtype=int), 0, np.array([[4, 6]]))
    assert q.tolist() == [8]


def test_empty_history_uses_fallback():
    q = Rule(2.0, 3.2).order(np.zeros((1, 2), dtype=int), 0, np.zeros((1, 0), dtype=int))
    assert q.tolist() == [7]


def test_never_negative():
    q = Rule(1.0, 5.0).order(np.array([[60, 40]]), 0, np.full((1, 7), 5))
    assert q.tolist() == [0]


def test_ceil_applied_once():
    hist = np.array([[10, 10, 10, 10, 10, 10, 10.7]])
    q = Rule(1.0, 0.0).order(np.zeros((1, 2), dtype=int), 0, hist)
    assert q.tolist() == [11]


def test_vectorized_over_paths():
    x = np.array([[0, 0], [5, 5]])
    q = Rule(1.0, 0.0).order(x, 0, np.array([[4, 6], [10, 10]]))
    assert q.tolist() == [5, 0]


def test_exact_multiple_not_rounded_up():
    # k * mean is exactly 29 here; computing k * (116 / 7) first gives 29.000000000000004 -> 30
    hist = np.array([[16, 16, 16, 17, 17, 17, 17]])
    q = Rule(1.75, 0.0).order(np.zeros((1, 2), dtype=int), 0, hist)
    assert q.tolist() == [29]
