"""Result 3 (one-sided inclusion derivative) and Result 4 (optional asset) checks."""

import numpy as np
import pytest

from beyond_pairs.inclusion import (
    best_with_support,
    best_without,
    exclusion_direction,
    inclusion_derivative,
    inclusion_directions,
    inclusion_test,
)
from beyond_pairs.probability import direction_grid, scores
from beyond_pairs.simulation import TRUE_B

V = np.array([[1.0, 0.3], [0.3, 0.6]])
M = np.array([[0.30, -0.05], [-0.05, 0.04]])  # deliberately NOT proportional to V


def _random_case(rng):
    a = rng.normal(0, 1.0, 2)
    L = rng.normal(0, 1, (2, 2))
    Vr = L @ L.T + 0.2 * np.eye(2)
    L2 = rng.normal(0, 0.5, (2, 2))
    Mr = L2 @ L2.T + 0.01 * np.eye(2)
    return a, Vr, Mr


def test_exclusion_directions_hold_zero_of_that_asset():
    # Leaving A out of the true market gives 3B - 2C + D (up to sign and scale).
    w = TRUE_B @ exclusion_direction(TRUE_B, 0)
    assert abs(w[0]) < 1e-12
    assert np.allclose(w / w[1] * 3, [0, 3, -2, 1])
    for j in range(4):
        assert abs((TRUE_B @ exclusion_direction(TRUE_B, j))[j]) < 1e-12


@pytest.mark.parametrize("seed", range(20))
def test_one_sided_derivative_matches_finite_difference(seed):
    a, Vr, Mr = _random_case(np.random.default_rng(seed))
    j, rho, c, eps = seed % 4, 0.7, 0.02, 1e-7
    h0, _ = best_without(a, Vr, TRUE_B, j, c, Mr, rho)
    h0, d_long, d_short = inclusion_directions(h0, TRUE_B, j)
    z0 = scores(h0, a, Vr, TRUE_B, c, Mr, rho)[0]
    for d in (d_long, d_short):
        fd = (scores(h0 + eps * d, a, Vr, TRUE_B, c, Mr, rho)[0] - z0) / eps
        parts = inclusion_derivative(h0, d, a, Vr, TRUE_B, c, Mr, rho)
        assert np.isclose(parts["total"], fd, rtol=1e-4, atol=1e-5)
        assert np.isclose(sum(parts[k] for k in ("profit", "cost", "uncertainty", "risk")), parts["total"])


def test_cost_kink_gap_between_one_sided_derivatives():
    # Adding j long or short both pay 2c per unit of j: the two one-sided
    # derivatives sum to -4c|delta_j|/S (delta_j = 1 by construction).
    a = np.array([0.5, 0.2])
    h0 = exclusion_direction(TRUE_B, 3)
    h0, dl, ds = inclusion_directions(h0, TRUE_B, 3)
    S = np.sqrt(h0 @ V @ h0)
    for c in (0.02, 0.05):
        gl = inclusion_derivative(h0, dl, a, V, TRUE_B, c)["total"]
        gs = inclusion_derivative(h0, ds, a, V, TRUE_B, c)["total"]
        assert np.isclose(gl + gs, -4 * c / S)
    # Without costs there is no kink: the two one-sided derivatives are equal and opposite.
    a = np.array([0.5, 0.2])
    gl = inclusion_derivative(h0, dl, a, V, TRUE_B, 0.0)["total"]
    gs = inclusion_derivative(h0, ds, a, V, TRUE_B, 0.0)["total"]
    assert np.isclose(gl, -gs)


@pytest.mark.parametrize("seed", range(30))
def test_result4_optional_asset_never_lowers_the_optimum(seed):
    a, Vr, Mr = _random_case(np.random.default_rng(100 + seed))
    for rho in (0.0, 1.0):
        _, z_full, _ = best_with_support(a, Vr, TRUE_B, 0.02, Mr, rho, n_angles=720)
        for j in range(4):
            assert z_full >= best_without(a, Vr, TRUE_B, j, 0.02, Mr, rho)[1] - 1e-12


@pytest.mark.parametrize("seed", range(30))
def test_local_criterion_agrees_with_global_search(seed):
    """Positive one-sided derivative at the best j-free basket => the full optimum is
    strictly better. A corner optimum => both one-sided derivatives <= 0 there."""
    a, Vr, Mr = _random_case(np.random.default_rng(200 + seed))
    a = a * 0.2  # small edges make corner (excluded-asset) optima common
    for rho in (0.0, 1.0):
        h, z_full, excl = best_with_support(a, Vr, TRUE_B, 0.05, Mr, rho, n_angles=2880)
        for j in range(4):
            res = inclusion_test(a, Vr, TRUE_B, j, 0.05, Mr, rho)
            if res["gain"] > 1e-6:
                assert z_full > res["z0"]
        if excl is not None:
            assert inclusion_test(a, Vr, TRUE_B, excl, 0.05, Mr, rho)["gain"] <= 1e-9
            assert np.isclose(z_full, inclusion_test(a, Vr, TRUE_B, excl, 0.05, Mr, rho)["z0"])


def test_corners_exist_with_costs_and_vanish_without():
    rng = np.random.default_rng(7)
    A_pts = rng.normal(0, 0.3, (300, 2))
    n_corner = {c: sum(best_with_support(a, V, TRUE_B, c, n_angles=720)[2] is not None for a in A_pts)
                for c in (0.0, 0.05)}
    assert n_corner[0.0] == 0
    assert n_corner[0.05] > 0
