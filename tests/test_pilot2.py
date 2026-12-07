"""Pilot 2 panel and rule code, checked on simulated prices."""

import numpy as np
import pytest

from beyond_pairs.pilot2 import daily_returns, signal_panel, trades_from_rule
from beyond_pairs.simulation import MarketParams, simulate_market

KW = dict(Ts=(5, 10), rhos=(0.0, 0.5), n_boot=30)
RULE = {"T": 10, "rho": 0.5, "p_enter": 0.6}


@pytest.fixture(scope="module")
def P():
    return simulate_market(MarketParams(seed=11, x0=300.0, y0=200.0)).prices.values[:1300]


@pytest.fixture(scope="module")
def panel(P):
    return signal_panel(P, 5.0, **KW)


def test_panel_shape_and_money_columns(P, panel):
    sig, blocks = panel
    assert set(sig["T"]) == {5, 10} and set(sig["rho"]) == {0.0, 0.5}
    assert (blocks["rank"] == 2).all()
    x = sig[[f"x{i}" for i in range(4)]].values
    assert np.allclose(np.sum(np.abs(x) * P[sig.t.values], axis=1), 1.0)  # unit gross at entry
    assert np.allclose(sig.cost, 10e-4)  # 5 bp per side on 1 unit, predicted round trip
    assert np.allclose(sig.gross, np.sum(x * (P[sig.t.values + sig["T"].values] - P[sig.t.values]), axis=1))
    assert (sig.z <= sig.z0 + 1e-12).all()  # the robust score never exceeds the nominal one


def test_predictions_do_not_look_ahead(P, panel):
    P2 = P.copy()
    P2[1101:] += np.random.default_rng(1).normal(0, 5, P2[1101:].shape)
    a, b = panel[0], signal_panel(P2, 5.0, **KW)[0]
    pred = ["z", "z0", "edge", "cost", "risk", "unc", "x0", "x1", "x2", "x3"]
    assert np.allclose(a[a.t <= 1100][pred].values, b[b.t <= 1100][pred].values)


def test_trades_do_not_overlap_and_accounting_matches(P, panel):
    tr = trades_from_rule(panel[0], RULE)
    assert len(tr) > 3
    assert (np.diff(tr.t.values) >= 10).all()
    spaced = tr[np.r_[True, np.diff(tr.t.values) > 10]]  # drop back-to-back trades (costs net out there)
    spaced = spaced[np.r_[np.diff(spaced.t.values) > 10, True]]
    assert np.isclose(daily_returns(P, spaced, 10, 5.0).sum(), spaced.net.sum())


def test_margin_of_safety_filter_only_removes_trades(panel):
    loose = trades_from_rule(panel[0], RULE)
    strict = trades_from_rule(panel[0], {**RULE, "min_ratio": 3})
    assert len(strict) <= len(loose)
    assert (strict.edge >= 3 * strict.cost - 1e-15).all()
