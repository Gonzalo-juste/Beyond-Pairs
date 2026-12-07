"""Pilot 2, following research/pilot2_plan.md.

  download   adjusted closes 2010 - Nov 2026 (stocks/ETFs) and Nov 2017 - Nov 2026 (crypto)
  dev        signal panels + baselines on data CUT at 31 Dec 2022 (development period)
  holdout    the frozen rule (research/pilot2_rule.json) on 2023 - Nov 2026, run once

Run:  .venv/bin/python experiments/run_pilot2.py download|dev|holdout
"""

from __future__ import annotations

import json
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
warnings.filterwarnings("ignore")

from pilot import MAX_MISSING, WINDOW, account_prop, pilot_basket, pilot_pairs  # noqa: E402
from pilot2 import CRYPTO_START, DEV_END, END, START, UNIVERSE, bps_for, signal_panel  # noqa: E402

RAW = ROOT / "data" / "raw2"
PANEL = ROOT / "data" / "panel"
OUT = ROOT / "results"


def download():
    import yfinance as yf

    from run_pilot import _system_dns_session

    RAW.mkdir(parents=True, exist_ok=True)
    end_excl = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for label, start, pick in [("equity", START, lambda c: c != "crypto"), ("crypto", CRYPTO_START, lambda c: c == "crypto")]:
        tickers = sorted({t for c, g in UNIVERSE.values() if pick(c) for t in g})
        df = yf.download(tickers, start=start, end=end_excl, auto_adjust=True, progress=False,
                         session=_system_dns_session())["Close"]
        df.to_csv(RAW / f"{label}.csv")
        days = df.notna().sum()
        # Counts only: no prices or returns are shown, so the holdout stays unseen.
        print(f"{label}: {df.shape[1]} tickers x {df.shape[0]} days, {df.index.min().date()} to {df.index.max().date()}")
        print("  tickers with under 99% of days:", days[days < 0.99 * len(df)].to_dict())


def load(asset_class: str, cut: str | None) -> pd.DataFrame:
    raw = pd.read_csv(RAW / ("crypto.csv" if asset_class == "crypto" else "equity.csv"), index_col=0, parse_dates=True)
    return raw.loc[:cut] if cut else raw


def group_prices(raw: pd.DataFrame, tickers):
    if any(t not in raw or raw[t].notna().sum() == 0 for t in tickers):
        return None, 1.0
    sub = raw[tickers]
    common = sub.dropna()
    return common, 1 - len(common) / int(sub.notna().any(axis=1).sum())


def _one_group(args):
    name, cut, tag = args
    asset_class, tickers = UNIVERSE[name]
    prices, miss = group_prices(load(asset_class, cut), tickers)
    if prices is None or miss > MAX_MISSING or len(prices) < WINDOW + 300:
        return name, "dropped: missing data"
    P, bps = prices.values, bps_for(asset_class)
    sig, blocks = signal_panel(P, bps)
    base = {}
    for arm, fn in [("A pairs", pilot_pairs), ("B basket z", pilot_basket)]:
        X, tr = fn(P, bps=bps)
        base[arm] = {"ret": account_prop(P, X, WINDOW, bps).ret.values, "n_trades": len(tr),
                     "win": float((tr.pnl > 0).mean()) if len(tr) else np.nan}
    (PANEL / tag).mkdir(parents=True, exist_ok=True)
    pickle.dump({"name": name, "asset_class": asset_class, "tickers": tickers, "bps": bps, "dates": prices.index,
                 "P": P, "sig": sig, "blocks": blocks, "base": base}, open(PANEL / tag / f"{name}.pkl", "wb"))
    return name, f"ok: {len(P)} days, {len(sig)} signals, rank>=1 in {int((blocks['rank'] > 0).sum())} of {len(blocks)} blocks"


def build(cut: str | None, tag: str, workers: int = 8):
    jobs = [(name, cut, tag) for name in UNIVERSE]
    with ProcessPoolExecutor(workers) as ex:
        for name, msg in ex.map(_one_group, jobs):
            print(f"{name:<26} {msg}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "download":
        download()
    elif cmd == "dev":
        build(DEV_END, "dev")
    elif cmd == "holdout":
        rule_file = ROOT / "research" / "pilot2_rule.json"
        assert rule_file.exists(), "freeze the rule first (research/pilot2_rule.json)"
        from pilot2_holdout import main  # written and checksummed at the freeze

        build(None, "full")
        main(json.load(open(rule_file)))
