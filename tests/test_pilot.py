"""Pilot code checked on simulated prices, where the right answers are known."""

import numpy as np
import pandas as pd
import pytest

from beyond_pairs.pilot import (
    account_prop,
    eligibility,
    hac_t,
    pilot_basket,
    pilot_pairs,
    pilot_prob,
    rank_and_B,
    trade_pnl_prop,
)
from beyond_pairs.simulation import MarketParams, simulate_market

VSLOW = np.array([[0.99, 0.03], [0.01, 0.80]])


@pytest.fixture(scope="module")
def P4():
    return simulate_market(MarketParams(seed=11, F=VSLOW, x0=300.0, y0=200.0)).prices.values


@pytest.fixture(scope="module")
def P3(P4):
    return P4[:, :3]  # A, B, C: only one relationship (C - A - B = Z)


@pytest.fixture(scope="module")
def PH():
    return simulate_market(MarketParams(seed=11, x0=300.0, y0=200.0)).prices.values  # homogeneous


def test_rank_detection(PH):
    assert rank_and_B(PH[:1000])[0] == 2
    assert rank_and_B(PH[:1000, :3])[0] == 1


def test_slow_relationship_is_hard_to_detect(P4):
    # Half-life ~82 days: 1,000 days are often not enough to see it (a power warning).
    assert rank_and_B(P4[:1000])[0] in (1, 2)


def test_rank_zero_for_random_walks():
    rng = np.random.default_rng(0)
    W = 100 + np.cumsum(rng.normal(0, 1, (1000, 4)), axis=0)
    assert rank_and_B(W)[0] == 0


STRATS = {
    "pairs": lambda P, **k: pilot_pairs(P, **k),
    "basket": lambda P, **k: pilot_basket(P, **k),
    "prob": lambda P, **k: pilot_prob(P, **k),
    "robust": lambda P, **k: pilot_prob(P, rho=0.5, n_boot=30, **k),
}


@pytest.mark.parametrize("which", ["P4", "P3"])
@pytest.mark.parametrize("name", STRATS)
def test_accounting_identity_without_costs(request, which, name):
    P = request.getfixturevalue(which)
    X, tr = STRATS[name](P, bps=0.0)
    assert len(tr) > 0
    assert np.isclose(account_prop(P, X, 1000, bps=0.0).ret.sum(), tr.pnl.sum())
    assert np.all(X[-1] == 0)
    for e in tr.entry:
        assert np.isclose(np.sum(np.abs(X[e]) * P[e]), 1.0)


def test_proportional_cost_of_a_ten_day_trade(P4):
    X, tr = pilot_prob(P4)
    e, x = int(tr.entry.iloc[0]), int(tr.exit.iloc[0])
    w = X[e]
    expected = w @ (P4[x] - P4[e]) - 5e-4 * (np.abs(w) @ P4[e] + np.abs(w) @ P4[x])
    assert np.isclose(trade_pnl_prop(P4, X, e, x), expected)


@pytest.mark.parametrize("name", STRATS)
def test_no_look_ahead(P4, name):
    P2 = P4.copy()
    P2[1181:] += np.random.default_rng(1).normal(0, 5, P2[1181:].shape)
    assert np.allclose(STRATS[name](P4)[0][:1181], STRATS[name](P2)[0][:1181])


def test_eligibility_uses_first_window_only(PH):
    df = pd.DataFrame(PH)
    spoiled = df.copy()
    spoiled.iloc[1000:] = np.random.default_rng(2).normal(0, 50, spoiled.iloc[1000:].shape)
    assert eligibility(df, 0.0)["rank_first_window"] == eligibility(spoiled, 0.0)["rank_first_window"] == 2
    assert eligibility(df, 0.02)["eligible"] is False


def test_hac_t_close_to_plain_t_for_independent_data():
    d = np.random.default_rng(3).normal(0.1, 1, 5000)
    plain = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    assert abs(hac_t(d) - plain) < 0.5
