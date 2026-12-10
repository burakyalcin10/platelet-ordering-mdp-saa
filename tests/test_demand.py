import numpy as np
from scipy import stats

from perishable.demand import WeekdayDemand, fit_weekday, pmf_table, pooled, sample_paths


def test_fit_recovers_moments():
    rng = np.random.default_rng(1)
    means = np.array([12.0, 13, 14, 13, 14, 7, 7])
    vars_ = np.array([30.0, 35, 40, 30, 38, 20, 15])
    wd = WeekdayDemand(means, vars_)
    x = sample_paths(wd, 0, 1, 70_000, rng)[0]
    fit = fit_weekday(x, np.arange(70_000) % 7)
    assert np.all(np.abs(fit.mean / means - 1) < 0.03)
    assert np.all(np.abs(fit.var / vars_ - 1) < 0.05)


def test_pmf_rows_sum_to_one_and_tail_absorbed():
    wd = WeekdayDemand(np.array([10.0, 20.0]), np.array([25.0, 50.0]))
    pmf = pmf_table(wd)
    assert np.allclose(pmf.sum(axis=1), 1.0)
    assert np.all(pmf[:, -1] > 0)
    assert stats.nbinom.cdf(pmf.shape[1] - 1, *_nb(20.0, 50.0)) >= 1 - 1e-6


def _nb(mean, var):
    return mean**2 / (var - mean), mean / var


def test_poisson_fallback_when_underdispersed():
    wd = WeekdayDemand(np.array([6.0]), np.array([5.0]))
    pmf = pmf_table(wd)
    d = np.arange(pmf.shape[1] - 1)
    assert np.allclose(pmf[0, :-1], stats.poisson.pmf(d, 6.0))


def test_pooled_total_variance():
    p = pooled(WeekdayDemand(np.array([10.0, 20.0]), np.array([10.0, 30.0])))
    assert p.mean.shape == (1,)
    assert np.isclose(p.mean[0], 15.0) and np.isclose(p.var[0], 45.0)


def test_sample_paths_weekday_alignment():
    means = np.zeros(7)
    means[2] = 10.0
    wd = WeekdayDemand(means, np.where(means > 0, 20.0, 0.0))
    paths = sample_paths(wd, 5, 3, 70, np.random.default_rng(0))
    cols = np.nonzero(paths.sum(axis=0))[0]
    assert len(cols) > 0
    assert np.all((5 + cols) % 7 == 2)
