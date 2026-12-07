"""Shared helpers for the Pilot 2 analysis: load panels, turn a rule into portfolio returns."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pilot import WINDOW, hac_t  # noqa: E402
from pilot2 import daily_returns, trades_from_rule  # noqa: E402

PANEL = ROOT / "data" / "panel"


def load_panels(tag: str) -> dict:
    return {p.stem: pickle.load(open(p, "rb")) for p in sorted((PANEL / tag).glob("*.pkl"))}


def to_business_days(s: pd.Series) -> pd.Series:
    """Crypto trades 7 days a week: add weekend returns to the next business day."""
    idx = s.index.map(lambda d: d if d.weekday() < 5 else d + pd.offsets.BDay(1))
    return s.groupby(idx).sum()


def as_series(g: dict, ret: np.ndarray) -> pd.Series:
    s = pd.Series(ret, index=g["dates"][WINDOW:])
    return to_business_days(s) if g["asset_class"] == "crypto" else s


def group_trades(g: dict, rule: dict) -> pd.DataFrame:
    sig = g["sig"]
    tr = trades_from_rule(sig, rule) if len(sig) else sig.copy()  # a group that never cointegrates
    tr = tr.assign(date=g["dates"][tr.t.values] if len(tr) else [], group=g["name"], asset_class=g["asset_class"])
    return tr


def group_returns(g: dict, rule: dict) -> tuple[pd.Series, pd.DataFrame]:
    tr = group_trades(g, rule)
    return as_series(g, daily_returns(g["P"], tr, rule["T"], g["bps"])), tr


def allowed(g: dict, rule: dict) -> bool:
    classes = rule.get("asset_classes")
    groups = rule.get("groups")
    return (classes is None or g["asset_class"] in classes) and (groups is None or g["name"] in groups)


def portfolio(panels: dict, rule: dict) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Equal capital in EVERY universe group with data; groups the rule excludes sit in cash.
    Returns (portfolio daily return, per-group daily returns, all trades)."""
    cols, trades = {}, []
    for name, g in panels.items():
        if allowed(g, rule):
            s, tr = group_returns(g, rule)
            trades.append(tr)
        else:
            s = as_series(g, np.zeros(len(g["P"]) - WINDOW))
        cols[name] = s
    R = pd.DataFrame(cols).sort_index()
    return R.mean(axis=1), R, (pd.concat(trades, ignore_index=True) if trades else pd.DataFrame())


def baseline(panels: dict, arm: str) -> tuple[pd.Series, pd.DataFrame]:
    R = pd.DataFrame({n: as_series(g, g["base"][arm]["ret"]) for n, g in panels.items()}).sort_index()
    return R.mean(axis=1), R


def sharpe(r: pd.Series) -> float:
    r = r.dropna()
    return float(np.sqrt(252) * r.mean() / r.std(ddof=1)) if r.std(ddof=1) > 0 else 0.0


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 30 or r.std(ddof=1) == 0:
        return {"sharpe": 0.0, "t": 0.0, "ann_ret_pct": 0.0, "max_dd_pct": 0.0, "days": len(r)}
    cum = r.cumsum()
    return {"sharpe": sharpe(r), "t": hac_t(r.values), "ann_ret_pct": 100 * 252 * r.mean(),
            "max_dd_pct": 100 * float((np.maximum.accumulate(np.r_[0, cum.values])[1:] - cum.values).max()),
            "days": len(r)}
