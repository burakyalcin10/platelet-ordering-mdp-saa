import numpy as np

from perishable.demand import WeekdayDemand, pmf_table, sample_paths
from perishable.dp import DPPolicy, solve_rvi
from perishable.sim import mean_cost, simulate


def _small_weekly():
    means = np.array([4.0, 5, 6, 5, 6, 2, 2])
    return WeekdayDemand(means, 2 * means)


def test_zero_penalty_orders_nothing():
    pmf = pmf_table(WeekdayDemand(np.array([4.0]), np.array([8.0])))
    sol = solve_rvi(pmf, m=2, p=0.0, h=0.01)
    assert np.all(sol.actions == 0)
    assert abs(sol.g) < 1e-9


def test_deterministic_demand_optimal_cost():
    pmf = np.zeros((1, 5))
    pmf[0, 4] = 1.0
    sol = solve_rvi(pmf, m=2, p=5.0, h=0.01)
    assert abs(sol.g) < 1e-9
    assert sol.actions[0, 0] == 4
    assert sol.status == "solved"


def test_matches_policy_simulation():
    wd = _small_weekly()
    pmf = pmf_table(wd)
    sol = solve_rvi(pmf, m=3, p=4.0, h=0.01)
    paths = sample_paths(wd, 0, 400, 2050, np.random.default_rng(7))
    res = simulate(DPPolicy(sol, m=3), paths, 0, m=3, warmup=50)
    c = mean_cost(res, 4.0, 0.01)
    se = c.std(ddof=1) / np.sqrt(len(c))
    assert abs(c.mean() - sol.g) < 3 * se


def test_upcoming_weekday_row_used():
    means = np.zeros(7)
    means[2] = 5.0
    pmf = pmf_table(WeekdayDemand(means, np.where(means > 0, 10.0, 0.0)))
    sol = solve_rvi(pmf, m=3, p=4.0, h=0.01)
    assert sol.actions[2, 0] > 0
    for w in (0, 1, 3, 4, 5, 6):
        assert np.all(sol.actions[w] == 0)


def test_hit_bound_flag():
    pmf = pmf_table(WeekdayDemand(np.array([10.0]), np.array([20.0])))
    assert solve_rvi(pmf, m=2, p=8.0, h=0.01, qmax=2).hit_bound is True
    assert solve_rvi(pmf, m=2, p=8.0, h=0.01).hit_bound is False


def test_chunked_path_matches_stored(monkeypatch):
    import perishable.dp as dp
    pmf = pmf_table(_small_weekly())
    stored = solve_rvi(pmf, m=3, p=4.0, h=0.01)
    monkeypatch.setattr(dp, "_STORE_LIMIT", 0)
    chunked = solve_rvi(pmf, m=3, p=4.0, h=0.01)
    assert abs(stored.g - chunked.g) < 1e-9
    assert np.array_equal(stored.actions, chunked.actions)


def test_hit_bound_flag_fires_at_the_default_bound():
    pmf = np.zeros((1, 6))
    pmf[0, 5] = 1.0                                            # demand is always 5 = dmax: order 5 every day
    assert solve_rvi(pmf, m=2, p=8.0, h=0.01).hit_bound is True


def test_status_reports_unconverged_run():
    sol = solve_rvi(pmf_table(_small_weekly()), m=3, p=4.0, h=0.01, max_cycles=1)
    assert sol.status == "max_cycles"
