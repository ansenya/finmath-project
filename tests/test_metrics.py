# The unit tests in this file were written with a generative AI assistant (Claude, Anthropic).
"""Tests of src/abm/metrics.py.

Each statistic is checked in two ways: exact algebraic properties (invariances, shapes,
agreement with a direct formula), which must hold to floating-point precision, and
recovery of a known population value from a large simulated sample. For the second
kind the tolerance is a few standard errors of the estimator, stated next to each test,
so a failure means a bug and not bad luck. All random draws are seeded.
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abm.metrics import (  # noqa: E402
    acf,
    bootstrap_ci,
    excess_kurtosis,
    extreme_share,
    garch11,
    realised_vol,
    returns_after_burn_in,
)


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def simulate_garch(omega, alpha, beta, n, seed=0, burn=500):
    """GARCH(1,1) with Gaussian innovations, started at the unconditional variance."""
    g = rng(seed)
    z = g.standard_normal(n + burn)
    e = np.empty(n + burn)
    s2 = omega / (1 - alpha - beta)
    for t in range(n + burn):
        e[t] = np.sqrt(s2) * z[t]
        s2 = omega + alpha * e[t] ** 2 + beta * s2
    return e[burn:]


def simulate_ar1(phi, n, seed=0, burn=1000):
    g = rng(seed)
    eps = g.standard_normal(n + burn)
    x = np.empty(n + burn)
    x[0] = eps[0]
    for t in range(1, n + burn):
        x[t] = phi * x[t - 1] + eps[t]
    return x[burn:]


# ---------------------------------------------------------------- returns_after_burn_in
def test_returns_drop_burn_in_and_are_log_differences():
    R, T, b = 3, 40, 10
    log_p = np.cumsum(rng(1).normal(0, 0.01, (R, T)), axis=1)
    r = returns_after_burn_in(log_p, b)
    assert r.shape == (R, T - b - 1)
    # the first return is p_{b+1} - p_b: nothing from the burn-in leaks in
    assert np.allclose(r[:, 0], log_p[:, b + 1] - log_p[:, b])
    # returns telescope back to the log-price change over the evaluation window
    assert np.allclose(r.sum(axis=1), log_p[:, -1] - log_p[:, b])


# ---------------------------------------------------------------- realised_vol
def test_realised_vol_annualises_daily_volatility():
    # sd of the sample sd is about sigma / sqrt(2n): with n = 100 000 that is 0.22% of sigma
    sigma_annual, n = 0.2, 100_000
    r = rng(2).normal(0.0, sigma_annual / np.sqrt(252), n)
    assert realised_vol(r) == pytest.approx(sigma_annual, rel=0.01)


def test_realised_vol_is_scale_equivariant_and_shift_invariant():
    r = rng(3).standard_t(5, (4, 500)) * 0.01
    v = realised_vol(r)
    assert np.allclose(realised_vol(-3.0 * r), 3.0 * v)
    assert np.allclose(realised_vol(r + 0.002), v)  # a drift is not volatility


def test_realised_vol_is_computed_per_replication():
    r = rng(4).normal(0, 0.01, (5, 300))
    v = realised_vol(r)
    assert v.shape == (5,)
    assert np.allclose(v, [realised_vol(row) for row in r])


# ---------------------------------------------------------------- excess_kurtosis
@pytest.mark.parametrize(
    "name, draw, expected, tol",
    [
        # sd of sample excess kurtosis is about sqrt(24/n) = 0.011 for the normal at n = 200 000
        ("normal", lambda g, n: g.standard_normal(n), 0.0, 0.05),
        # uniform: -6/5; light tails, so the estimator is very precise
        ("uniform", lambda g, n: g.uniform(-1, 1, n), -1.2, 0.02),
        # Laplace: 3; all moments finite, sd of the estimate about 0.04 at n = 200 000
        ("laplace", lambda g, n: g.laplace(0, 1, n), 3.0, 0.2),
    ],
)
def test_excess_kurtosis_matches_known_distributions(name, draw, expected, tol):
    x = draw(rng(5), 200_000)
    assert excess_kurtosis(x) == pytest.approx(expected, abs=tol), name


def test_excess_kurtosis_is_affine_invariant_and_per_row():
    x = rng(6).laplace(0, 1, (3, 2000))
    k = excess_kurtosis(x)
    assert k.shape == (3,)
    assert np.allclose(excess_kurtosis(-7.0 * x + 2.0), k)
    assert np.allclose(k, [excess_kurtosis(row) for row in x])


# ---------------------------------------------------------------- acf
def test_acf_matches_direct_formula():
    x = rng(7).standard_normal((2, 300))
    lags = [1, 2, 5, 17]
    got = acf(x, lags)
    assert got.shape == (2, len(lags))
    for i, row in enumerate(x):
        d = row - row.mean()
        want = [np.dot(d[l:], d[:-l]) / np.dot(d, d) for l in lags]
        assert np.allclose(got[i], want)


def test_acf_of_ar1_decays_geometrically():
    # Bartlett: sd of the lag-k estimate of an AR(1) is at most sqrt((1+phi^2)/((1-phi^2) n)), about 0.006 here
    phi, n = 0.6, 100_000
    x = simulate_ar1(phi, n, seed=8)
    got = acf(x, [1, 2, 3, 5])[0]
    assert np.allclose(got, phi ** np.array([1, 2, 3, 5]), atol=0.025)


def test_acf_of_white_noise_is_within_bartlett_band():
    n = 20_000
    x = rng(9).standard_normal(n)
    got = acf(x, range(1, 21))[0]
    assert np.all(np.abs(got) < 4 / np.sqrt(n))


def test_acf_is_bounded_and_sees_sign_flips():
    # the estimator uses the full-sample denominator, so |acf| <= 1 always holds
    x = rng(10).standard_t(2, (20, 50))
    assert np.all(np.abs(acf(x, range(1, 30))) <= 1 + 1e-12)
    # for +1, -1, +1, ... the full-sample denominator gives exactly (-1)^k (n - k) / n
    n = 1000
    alternating = np.tile([1.0, -1.0], n // 2)
    lags = np.array([1, 2, 3, 10])
    assert np.allclose(acf(alternating, lags)[0], (-1.0) ** lags * (n - lags) / n)


def test_acf_of_abs_returns_detects_volatility_clustering():
    # this is how acf enters the stylized-facts table: |r| of a GARCH series is autocorrelated, of iid noise is not
    e = simulate_garch(0.05, 0.10, 0.85, 20_000, seed=11)
    iid = rng(12).standard_normal(20_000)
    assert acf(np.abs(e), range(1, 21)).mean() > 0.05
    assert abs(acf(np.abs(iid), range(1, 21)).mean()) < 0.01


# ---------------------------------------------------------------- extreme_share
def test_extreme_share_counts_injected_spikes_exactly():
    n, spikes = 10_000, 5
    r = rng(13).standard_normal(n)
    r[rng(14).choice(n, spikes, replace=False)] = 50.0
    # spikes inflate the sd to about 1.5, so the threshold is about 6: every spike is above it,
    # and P(|N(0,1)| > 6) * n is about 2e-5, so no Gaussian day is
    assert extreme_share(r) == pytest.approx(spikes / n)


def test_extreme_share_matches_normal_tail_and_rises_with_fat_tails():
    n = 1_000_000
    p_normal = 2 * stats.norm.sf(4.0)  # 6.3e-5, about 63 days expected; Poisson sd about 8
    share = extreme_share(rng(15).standard_normal(n))
    assert share == pytest.approx(p_normal, rel=0.4)
    t3 = rng(16).standard_t(3, n)
    assert extreme_share(t3) > 5 * p_normal


def test_extreme_share_is_per_row_and_scale_free():
    r = rng(17).standard_t(3, (4, 5000))
    s = extreme_share(r)
    assert s.shape == (4,)
    assert np.allclose(extreme_share(0.01 * r + 3.0), s)
    assert np.allclose(s, [extreme_share(row) for row in r])


# ---------------------------------------------------------------- garch11
def test_garch_recovers_each_parameter():
    omega, alpha, beta = 0.05, 0.10, 0.85
    fit = garch11(simulate_garch(omega, alpha, beta, 8000, seed=18))
    # QML standard errors at n = 8000 are roughly 0.01 for alpha and 0.02 for beta
    assert fit["alpha"] == pytest.approx(alpha, abs=0.04)
    assert fit["beta"] == pytest.approx(beta, abs=0.06)
    assert fit["persistence"] == pytest.approx(alpha + beta, abs=0.03)
    # the fitted unconditional variance should match the population one
    assert fit["omega"] / (1 - fit["persistence"]) == pytest.approx(omega / (1 - alpha - beta), rel=0.25)


def test_garch_does_not_depend_on_the_units_of_returns():
    # the fit standardises the data: alpha and beta must not change, omega must scale with c^2
    e = simulate_garch(0.05, 0.10, 0.85, 3000, seed=19)
    c = 0.01  # percent -> fractions
    a, b = garch11(e), garch11(c * e)
    assert b["alpha"] == pytest.approx(a["alpha"], rel=1e-3)
    assert b["beta"] == pytest.approx(a["beta"], rel=1e-3)
    assert b["omega"] == pytest.approx(c**2 * a["omega"], rel=1e-3)


def test_garch_finds_no_arch_effect_in_iid_noise():
    # beta is not identified when alpha = 0, so only alpha is tested
    fit = garch11(rng(20).standard_normal(5000))
    assert fit["alpha"] < 0.03


def test_garch_near_unit_root_respects_the_stationarity_bound():
    # the report flags persistence estimates that pile up at the bound; check the bound itself
    fit = garch11(simulate_garch(0.002, 0.07, 0.925, 6000, seed=21))
    assert 0.97 < fit["persistence"] < 0.9999
    assert fit["omega"] > 0 and fit["alpha"] >= 0 and fit["beta"] >= 0


# ---------------------------------------------------------------- bootstrap_ci
def test_bootstrap_is_reproducible_and_seed_dependent():
    x = rng(22).standard_normal(60)
    assert bootstrap_ci(np.mean, x, n_boot=500, seed=1) == bootstrap_ci(np.mean, x, n_boot=500, seed=1)
    assert bootstrap_ci(np.mean, x, n_boot=500, seed=1) != bootstrap_ci(np.mean, x, n_boot=500, seed=2)


def test_bootstrap_intervals_are_nested_by_level():
    # same seed -> same bootstrap draws, so a 99% interval must contain the 90% one
    x = rng(23).exponential(1.0, 80)
    lo90, hi90 = bootstrap_ci(np.median, x, n_boot=2000, seed=3, level=0.90)
    lo99, hi99 = bootstrap_ci(np.median, x, n_boot=2000, seed=3, level=0.99)
    assert lo99 <= lo90 <= np.median(x) <= hi90 <= hi99


def test_bootstrap_of_constant_sample_is_degenerate():
    assert bootstrap_ci(np.mean, np.full(30, 0.7), n_boot=200) == pytest.approx((0.7, 0.7))


def test_bootstrap_resamples_whole_replications():
    # rows are replications: a paired statistic must see both columns of the same row,
    # otherwise the common-random-numbers design would be broken in the CIs
    x = rng(24).standard_normal(50)
    pairs = np.column_stack([x, x])
    assert bootstrap_ci(lambda s: np.mean(s[:, 0] - s[:, 1]), pairs, n_boot=300) == (0.0, 0.0)


def test_bootstrap_two_samples_are_resampled_independently():
    # CI of a difference of means from two independent samples has width about 2 * 1.96 * sqrt(s1^2/n1 + s2^2/n2)
    g = rng(25)
    x, y = g.normal(0, 1, 400), g.normal(0, 2, 100)
    lo, hi = bootstrap_ci(lambda a, b: a.mean() - b.mean(), x, y, n_boot=4000)
    expected = 2 * 1.96 * np.sqrt(1 / 400 + 4 / 100)
    assert hi - lo == pytest.approx(expected, rel=0.15)
    assert lo < x.mean() - y.mean() < hi


def test_bootstrap_mean_ci_has_nominal_coverage():
    # 300 experiments with a known mean; the coverage estimate has sd sqrt(.95 * .05 / 300) = 0.013,
    # and the percentile interval under-covers slightly at n = 40, so the band is asymmetric
    g = rng(26)
    hits = 0
    for k in range(300):
        lo, hi = bootstrap_ci(np.mean, g.normal(1.0, 2.0, 40), n_boot=1000, seed=k)
        hits += lo <= 1.0 <= hi
    assert 0.89 <= hits / 300 <= 0.98
