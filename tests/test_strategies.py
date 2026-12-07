"""Experiment C backtest: accounting identities, sizing, and no look-ahead."""

import numpy as np
import pytest

from beyond_pairs.costs import round_trip_cost
from beyond_pairs.simulation import MarketParams, simulate_market
from beyond_pairs.strategies import (
    _zband,
    account,
    basket_zscore,
    metrics,
    pairs_zscore,
    probability_selection,
    trade_pnl,
)

VSLOW = np.array([[0.99, 0.03], [0.01, 0.80]])


@pytest.fixture(scope="module")
def P():
    return simulate_market(MarketParams(seed=7, F=VSLOW, x0=300.0, y0=200.0)).prices.values


STRATS = {
    "pairs": lambda P, **k: pairs_zscore(P, **k),
    "basket": lambda P, **k: basket_zscore(P, **k),
    "prob": lambda P, **k: probability_selection(P, **k),
    "robust": lambda P, **k: probability_selection(P, rho=1.0, n_boot=30, **k),
}


def test_zband_hysteresis():
    assert _zband(0, 2.5) == -1 and _zband(0, -2.5) == 1 and _zband(0, 1.9) == 0
    assert _zband(-1, 1.0) == -1 and _zband(-1, 0.4) == 0
    assert _zband(1, -1.0) == 1 and _zband(1, -0.4) == 0


@pytest.mark.parametrize("name", STRATS)
def test_accounting_identity_without_costs(P, name):
    # With c = 0 the daily P&L must add up to the sum of the round trips.
    X, tr = STRATS[name](P, c=0.0)
    assert np.isclose(account(P, X, c=0.0).ret.sum(), tr.pnl.sum())


@pytest.mark.parametrize("name", STRATS)
def test_flat_at_the_end_and_unit_gross_at_entry(P, name):
    X, tr = STRATS[name](P)
    assert np.all(X[-1] == 0)
    for e in tr.entry:
        assert np.isclose(np.sum(np.abs(X[e]) * P[e]), 1.0)


@pytest.mark.parametrize("name", STRATS)
def test_daily_costs_never_exceed_trade_costs(P, name):
    # Back-to-back trades share a close-and-reopen, so netted daily costs <= full costs.
    X, tr = STRATS[name](P)
    assert account(P, X).ret.sum() >= tr.pnl.sum() - 1e-12


def test_probability_trades_match_model_definition(P):
    X, tr = probability_selection(P)
    assert (tr.exit - tr.entry == 10).all()
    for e, x in zip(tr.entry, tr.exit):
        w = X[e]
        assert np.isclose(trade_pnl(P, X, e, x, 0.02), w @ (P[x] - P[e]) - round_trip_cost(w, 0.02))


@pytest.mark.parametrize("name", STRATS)
def test_no_look_ahead(P, name):
    # Changing prices after day 1180 must not change any position before it.
    P2 = P.copy()
    P2[1181:] += np.random.default_rng(0).normal(0, 5, P2[1181:].shape)
    X1, _ = STRATS[name](P)
    X2, _ = STRATS[name](P2)
    assert np.allclose(X1[:1181], X2[:1181])


def test_metrics_on_known_series():
    import pandas as pd

    d = pd.DataFrame({"ret": [0.01, -0.02, 0.01, 0.0], "turnover": [1, 0, 0, 1], "invested": [1, 1, 1, 0]})
    tr = pd.DataFrame({"entry": [0], "exit": [3], "pnl": [0.0]})
    m = metrics(d, tr)
    assert np.isclose(m["max_dd_pct"], 2.0)  # peak 0.01 -> trough -0.01
    assert np.isclose(m["ann_return_pct"], 0.0)
