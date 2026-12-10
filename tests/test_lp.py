import numpy as np

from perishable.demand import WeekdayDemand, pmf_table
from perishable.dp import solve_rvi
from perishable.lp import solve_lp, stationary_metrics


def _pmf():
    return pmf_table(WeekdayDemand(np.array([3.0]), np.array([6.0])))[0]


def test_penalty_lp_equals_dp():
    for m in (2, 3):
        lp = solve_lp(_pmf(), m=m, h=0.01, p=4.0)
        dp = solve_rvi(_pmf()[None, :], m=m, p=4.0, h=0.01)
        assert lp.status == "optimal" and abs(lp.objective - dp.g) < 1e-6


def test_constraint_respected():
    lp = solve_lp(_pmf(), m=3, h=0.01, alpha=0.02)
    assert lp.shortage_rate <= 0.02 + 1e-8


def test_loose_constraint_orders_nothing():
    lp = solve_lp(_pmf(), m=3, h=0.01, alpha=1.0)
    assert abs(lp.objective) < 1e-9


def test_stationary_metrics_match_dp_value():
    dp = solve_rvi(_pmf()[None, :], m=3, p=4.0, h=0.01)
    st = stationary_metrics(dp.actions[0], _pmf(), m=3)
    assert abs(st["waste"] + 4.0 * st["shortage"] + 0.01 * st["onhand"] - dp.g) < 1e-6


def test_balance_matrix_same_in_chunks():
    """Building the balance constraints in small column chunks (to save memory) changes nothing."""
    from perishable.dp import transition_tables
    from perishable.lp import _balance_matrix
    pmf = _pmf()
    tr = transition_tables(3, len(pmf) - 1, len(pmf) - 1)
    whole = _balance_matrix(tr.next_idx, pmf, chunk_nnz=10**9)
    small = _balance_matrix(tr.next_idx, pmf, chunk_nnz=50)
    assert whole.shape == small.shape == (tr.next_idx.shape[0] + 1, tr.next_idx.shape[0] * tr.next_idx.shape[1])
    assert abs(whole - small).max() < 1e-15
    col = np.asarray(whole.sum(axis=0)).ravel()     # each column: +1 out, -pmf in, +1 normalization row
    assert np.allclose(col, 2.0 - pmf.sum())
