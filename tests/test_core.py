import numpy as np

from beyond_pairs.cointegration import johansen, normalise_on_rows, subspace_angles_deg
from beyond_pairs.forecasting import fit_var1, forecast_cov, forecast_mean, implied_K
from beyond_pairs.simulation import TRUE_B, MarketParams, simulate_market


def test_true_spreads_are_exact():
    m = simulate_market()
    U = m.prices.values @ TRUE_B
    np.testing.assert_allclose(U, m.spreads.values, atol=1e-10)


def test_simulation_is_reproducible():
    a = simulate_market().prices.values
    b = simulate_market().prices.values
    np.testing.assert_array_equal(a, b)


def test_var1_recovers_F_on_long_sample():
    p = MarketParams(n_obs=50_000, seed=1)
    fit = fit_var1(simulate_market(p).spreads.values)
    np.testing.assert_allclose(fit.F, p.F, atol=0.02)
    np.testing.assert_allclose(fit.Sigma, p.Sigma_eps, atol=0.02)


def test_forecast_formulas_limits():
    p = MarketParams()
    # One step ahead: V_1 = Sigma.
    np.testing.assert_allclose(forecast_cov(p.F, p.Sigma_eps, 1), p.Sigma_eps)
    # Long horizon: V_T -> stationary covariance.
    np.testing.assert_allclose(forecast_cov(p.F, p.Sigma_eps, 500), p.stationary_cov, atol=1e-8)
    # T = 0: the forecast is today's value.
    fit = fit_var1(simulate_market().spreads.values)
    u = np.array([1.5, -0.7])
    np.testing.assert_allclose(forecast_mean(fit, u, 0), u)


def test_implied_K_round_trip():
    from scipy.linalg import expm

    F = MarketParams().F
    np.testing.assert_allclose(expm(-implied_K(F)), F, atol=1e-10)


def test_johansen_recovers_rank_and_space():
    m = simulate_market()
    jo = johansen(m.prices.iloc[:1000])
    assert jo.rank_trace == 2
    beta = normalise_on_rows(jo.beta(2), [2, 3])
    assert np.max(subspace_angles_deg(beta, TRUE_B)) < 2.0
