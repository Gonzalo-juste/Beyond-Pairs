"""Checks that the code reproduces the theory (plan section 13)."""

import numpy as np

from beyond_pairs.costs import round_trip_cost
from beyond_pairs.forecasting import VAR1Fit, forecast_cov, forecast_mean
from beyond_pairs.probability import (
    best_direction,
    direction_grid,
    prob_profit,
    scores,
    switching_threshold,
    uncertainty_ratio,
)
from beyond_pairs.simulation import TRUE_B, MarketParams, simulate_market
from beyond_pairs.uncertainty import bootstrap_ensemble

A = np.array([0.8, 0.4])
V = np.array([[1.0, 0.2], [0.2, 0.5]])


def test_round_trip_cost():
    # 2 * 0.02 * (1 + 2 + 0 + 1) = 0.16
    assert np.isclose(round_trip_cost(np.array([1.0, -2.0, 0.0, 1.0]), 0.02), 0.16)


def test_course_worked_example_day5():
    # Slide 39: h = (1, -0.5), a = (0.8, 0.4), cost 0.1, V as above -> P ~ 70%.
    h = np.array([1.0, -0.5])
    gross = h @ A
    z = (gross - 0.1) / np.sqrt(h @ V @ h)
    assert np.isclose(gross, 0.6)
    assert np.isclose(h @ V @ h, 0.925)
    assert abs(prob_profit(z) - 0.70) < 0.01


def test_score_ignores_scale():
    h = np.array([0.6, -0.8])
    z1 = scores(h, A, V, TRUE_B, 0.02)[0]
    z2 = scores(5 * h, A, V, TRUE_B, 0.02)[0]
    assert np.isclose(z1, z2)


def test_result1_M_proportional_to_V_keeps_ranking():
    c_, rho = 0.3, 2.0
    M = c_ * V
    grid = direction_grid()
    z = scores(grid, A, V, TRUE_B, 0.02)
    zr = scores(grid, A, V, TRUE_B, 0.02, M, rho)
    np.testing.assert_allclose(zr, z - rho * np.sqrt(c_))  # same shift for every h
    assert np.argmax(z) == np.argmax(zr)


def test_result2_switching_threshold():
    M = np.array([[0.30, 0.0], [0.0, 0.01]])  # spread 1's edge is poorly estimated
    hA, hB = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    a = np.array([1.2, 0.6])
    zA, zB = (scores(np.vstack([hA, hB]), a, V, TRUE_B, 0.0)).tolist()
    uA, uB = uncertainty_ratio(hA, M, V), uncertainty_ratio(hB, M, V)
    assert zA > zB and uA > uB
    rho_star = switching_threshold(zA, zB, uA, uB)
    for rho, a_wins in [(rho_star - 0.01, True), (rho_star + 0.01, False)]:
        zrA, zrB = scores(np.vstack([hA, hB]), a, V, TRUE_B, 0.0, M, rho)
        assert (zrA > zrB) == a_wins


def test_probability_matches_monte_carlo():
    # Oracle VAR: simulate U_{t+T} many times and count profitable trades.
    p = MarketParams()
    rng = np.random.default_rng(0)
    T, u_t = 5, np.array([2.0, -1.0])
    fit = VAR1Fit(c=np.zeros(2), F=p.F, Sigma=p.Sigma_eps, resid=np.empty((0, 2)))  # exact truth
    a = u_t - forecast_mean(fit, u_t, T)
    VT = forecast_cov(p.F, p.Sigma_eps, T)
    h, z = best_direction(a, VT, TRUE_B, 0.02)
    chol = np.linalg.cholesky(p.Sigma_eps)
    U = np.tile(u_t, (200_000, 1))
    for _ in range(T):
        U = U @ p.F.T + rng.standard_normal(U.shape) @ chol.T
    pnl = (u_t - U) @ h - round_trip_cost(TRUE_B @ h, 0.02)
    assert abs(np.mean(pnl > 0) - prob_profit(z)) < 0.005


def test_bootstrap_M_shape_and_psd():
    from beyond_pairs.cointegration import estimate_B

    P = simulate_market().prices.values[:1000]
    ens = bootstrap_ensemble(P, estimate_B(P), T=10, n_boot=50, rng=np.random.default_rng(1))
    M = ens.M(P[-1])
    assert M.shape == (2, 2)
    assert np.all(np.linalg.eigvalsh(M) >= -1e-12)
    assert len(ens.B) >= 40  # few draws dropped
