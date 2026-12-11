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


def _full_grid_rvi(pmf, m, p, h, sweeps=400):
    """Reference: relative value iteration on the full grid x_j, q in 0..dmax (no total cap)."""
    P, D = pmf.shape
    L = D
    X = np.stack(np.unravel_index(np.arange(L ** (m - 1)), (L,) * (m - 1)), axis=1)
    strides = L ** np.arange(m - 2, -1, -1)
    nxt = np.zeros((len(X), L, D), dtype=np.int64)
    cost = np.zeros((len(X), L, D))
    for s, x in enumerate(X):
        for q in range(L):
            for d in range(D):
                inv, rem = list(x) + [q], d
                for j in range(m):
                    take = min(inv[j], rem)
                    inv[j] -= take
                    rem -= take
                nxt[s, q, d] = int(np.dot(inv[1:], strides))
                cost[s, q, d] = inv[0] + p * rem + h * sum(inv[1:])
    V = np.zeros((P, len(X)))
    for _ in range(sweeps):
        V_new = np.empty_like(V)
        for w in range(P - 1, -1, -1):
            v_next = V[0] if w == P - 1 else V_new[w + 1]
            V_new[w] = ((cost + v_next[nxt]) @ pmf[w]).min(axis=1)
        g = (V_new[0] - V[0]).mean() / P
        V = V_new - V_new[0, 0]
    return g


def test_pruned_model_matches_full_grid():
    """Capping the total stock at dmax does not change the optimal cost.

    At p = 32 on this tiny instance (dmax = 11) the cap is active in a few states the optimal policy
    never reaches, and hit_bound says so; the cost is still the full-grid optimum.
    """
    wd = WeekdayDemand(np.array([2.0, 3, 2]), np.array([3.0, 4, 3]))
    pmf = pmf_table(wd, tail=1e-3)
    for m, p, binds in ((2, 4.0, False), (3, 4.0, False), (3, 32.0, True)):
        sol = solve_rvi(pmf, m=m, p=p, h=0.01)
        assert sol.status == "solved" and sol.hit_bound is binds
        assert abs(sol.g - _full_grid_rvi(pmf, m, p, 0.01)) < 1e-6


def test_pruned_counts():
    pmf = pmf_table(_small_weekly())
    L = pmf.shape[1]
    sol = solve_rvi(pmf, m=3, p=4.0, h=0.01)
    assert sol.n_states == L * (L + 1) // 2                  # x_1 + x_2 <= dmax
    assert sol.n_pairs == L * (L + 1) * (L + 2) // 6         # x_1 + x_2 + q <= dmax


def test_policy_outside_model_orders_nothing():
    pmf = pmf_table(_small_weekly())
    sol = solve_rvi(pmf, m=3, p=4.0, h=0.01)
    big = sol.qmax
    x = np.array([[0, 0], [big, 1], [big + 5, 0]])
    q = DPPolicy(sol, 3).order(x, 0, np.zeros((3, 0)))
    assert q[0] == sol.actions[0, 0] and q[1] == 0 and q[2] == 0


def test_status_reports_unconverged_run():
    sol = solve_rvi(pmf_table(_small_weekly()), m=3, p=4.0, h=0.01, max_cycles=1)
    assert sol.status == "max_cycles"
