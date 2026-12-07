"""Gonzalo's section 11 checks that must always hold (items 1-4)."""

import numpy as np
import pytest

from beyond_pairs import handoff as H
from beyond_pairs.costs import round_trip_cost
from beyond_pairs.inclusion import inclusion_derivative

RHO_LONG, RHO_SHORT = (2.025 - 0.15) / 2.8875, (2.025 + 0.15) / 2.8875


# ----------------------------------------------------------------- item 1: rank gate (exact algebra)
def test_rank_gate_exact():
    base, case_i, case_ii = (H.exact_cointegration_space(g) for g in H.GAMMA.values())
    assert base.shape[1] == 1 and case_i.shape[1] == 2 and case_ii.shape[1] == 1
    assert np.allclose(case_ii[3], 0.0)  # Proposition 1: the new asset gets zero weight
    assert np.abs(case_i[3]).max() > 0.1  # case (i): a direction that uses D exists


def test_rank_gate_simulated_typical_seed():
    out = H.rank_gate_seed(2)  # Johansen over-detects on ~10% of seeds (seed 3 is one); see item1.json
    assert (out["rank_base"], out["rank_i"], out["rank_ii"]) == (1, 2, 1)
    assert out["D_weight_vec1_ii"] < 0.05


# ----------------------------------------------------------------- item 2: asset-level cost
def test_our_cost_equals_his_asset_level_cost():
    h = np.random.default_rng(0).normal(size=(500, 2))
    assert np.allclose(round_trip_cost(h @ H.EX_B.T, H.EX_C / 2), H.cost_his(h))
    assert np.all(H.cost_naive_spreads(h) >= H.cost_his(h) - 1e-12)


# ----------------------------------------------------------------- item 3: exact admission gate
@pytest.mark.parametrize("rho, regime", [(0.0, 1), (0.70, 0), (1.0, -1)])
def test_three_regimes(rho, regime):
    assert H.regime_numeric(rho) == regime


def test_crossings():
    assert abs(H.crossing_by_bisection(0.6, 0.7, "long") - RHO_LONG) < 1e-6
    assert abs(H.crossing_by_bisection(0.7, 0.8, "short") - RHO_SHORT) < 1e-6
    assert abs(RHO_LONG - 0.64935) < 1e-5 and abs(RHO_SHORT - 0.75325) < 1e-5


@pytest.mark.parametrize("rho", [0.0, 0.3, 0.7, 1.0, 2.0])
def test_track_a_and_track_b_derivatives_agree(rho):
    f = H.gate_formulas(rho)
    h0 = np.array([1.0, 0.0])
    S = np.sqrt(H.EX_V[0, 0])
    for sgn, expected in [(1.0, f["g"] - f["q"]), (-1.0, -f["g"] - f["q"])]:
        ours = inclusion_derivative(h0, np.array([0.0, sgn]), H.EX_A, H.EX_V, H.EX_B, H.EX_C / 2, H.EX_M, rho)["total"]
        assert np.isclose(ours * S, expected, atol=1e-12)


def test_table1():
    for rho, ratio, z0, zs in [(0.0, 0.6944, 0.9, 1.2658), (0.6, 0.0450, 0.75, 0.7515), (1.0, -0.0781, 0.65, 0.6664)]:
        h, z = H.global_opt(rho, n=50_001)
        assert abs(h[1] / h[0] - ratio) < 1e-3 and abs(z - zs) < 1e-4
        assert abs(H.gate_formulas(rho)["z0"] - z0) < 1e-12


# ----------------------------------------------------------------- item 4: Proposition 4 (null)
def test_ols_one_step_M_is_proportional_to_sigma():
    rng = np.random.default_rng(1)
    U = np.zeros((400, 2))
    for t in range(1, 400):
        U[t] = np.array([[0.9, 0.05], [0.02, 0.85]]) @ U[t - 1] + rng.normal(size=2)
    fit = H.var_ols(U)
    sp = H.spectral(H.m_analytic_one_step(fit, U[-1]), fit["Sigma"])
    assert abs(sp["ratio"] - 1) < 1e-9 and abs(sp["width"]) < 1e-9
