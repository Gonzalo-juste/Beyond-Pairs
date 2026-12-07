"""Pilot 2 final-strategy machinery: an ENSEMBLE of rules with optional risk sizing.

A strategy spec (this is what gets frozen in research/pilot2_rule.json):
  asset_classes  list of classes traded (others sit in cash)
  rules          list of {T, rho, p_enter}; the portfolio return is the average over rules
  target_risk    None = 1 unit of gross capital per trade (as everywhere else in the project)
                 x    = scale each trade so its PREDICTED T-day risk is x (fraction of the
                        group's capital), using only the model's own forecast at entry
  max_leverage   cap on that scale
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pilot2_lib import WINDOW, as_series, group_trades
from beyond_pairs.pilot2 import daily_returns


def sized(tr: pd.DataFrame, spec: dict, k: int) -> pd.DataFrame:
    if not len(tr) or not spec.get("target_risk"):
        return tr.assign(scale=1.0) if len(tr) else tr
    scale = np.minimum(spec["max_leverage"], spec["target_risk"] / tr.risk.astype(float))
    tr = tr.copy()
    for i in range(k):
        tr[f"x{i}"] = tr[f"x{i}"].astype(float) * scale
    return tr.assign(scale=scale, net=tr.net.astype(float) * scale, gross=tr.gross.astype(float) * scale)


def run_strategy(panels: dict, spec: dict):
    """Returns (portfolio daily return, per-group daily returns, all trades)."""
    cols, trades = {}, []
    for name, g in panels.items():
        k = g["P"].shape[1]
        if g["asset_class"] not in spec["asset_classes"]:
            continue
        parts = []
        for rule in spec["rules"]:
            tr = sized(group_trades(g, rule), spec, k)
            parts.append(daily_returns(g["P"], tr, rule["T"], g["bps"]))
            if len(tr):
                trades.append(tr.assign(T=rule["T"], rho=rule["rho"], p_enter=rule["p_enter"]))
        cols[name] = as_series(g, np.mean(parts, axis=0))
    R = pd.DataFrame(cols).sort_index()
    return R.mean(axis=1), R, (pd.concat(trades, ignore_index=True) if trades else pd.DataFrame())
