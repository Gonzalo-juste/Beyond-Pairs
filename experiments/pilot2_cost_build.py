"""Pilot 2 development: rebuild the panels at a different cost per side (data cut at DEV_END).
Run:  .venv/bin/python experiments/pilot2_cost_build.py <bps>   -> data/panel/dev_bps<bps>/"""
import pickle, sys, warnings
from concurrent.futures import ProcessPoolExecutor
import numpy as np
warnings.filterwarnings("ignore")
from pilot2_lib import PANEL, ROOT
sys.path.insert(0, str(ROOT / "experiments"))
from beyond_pairs.pilot import MAX_MISSING, WINDOW, account_prop, pilot_basket, pilot_pairs
from beyond_pairs.pilot2 import DEV_END, UNIVERSE, signal_panel
from run_pilot2 import group_prices, load

def one(args):
    name, bps = args
    asset_class, tickers = UNIVERSE[name]
    prices, miss = group_prices(load(asset_class, DEV_END), tickers)
    if prices is None or miss > MAX_MISSING or len(prices) < WINDOW + 300:
        return name
    P = prices.values
    sig, blocks = signal_panel(P, bps, Ts=(5, 10), rhos=(0.0, 0.5, 1.0))
    base = {}
    for arm, fn in [("A pairs", pilot_pairs), ("B basket z", pilot_basket)]:
        X, tr = fn(P, bps=bps)
        base[arm] = {"ret": account_prop(P, X, WINDOW, bps).ret.values, "n_trades": len(tr)}
    d = PANEL / f"dev_bps{bps:g}"; d.mkdir(parents=True, exist_ok=True)
    pickle.dump({"name": name, "asset_class": asset_class, "tickers": tickers, "bps": bps, "dates": prices.index,
                 "P": P, "sig": sig, "blocks": blocks, "base": base}, open(d / f"{name}.pkl", "wb"))
    return name

if __name__ == "__main__":
    bps = float(sys.argv[1])
    with ProcessPoolExecutor(8) as ex:
        n = len(list(ex.map(one, [(name, bps) for name in UNIVERSE])))
    print(f"built {n} groups at {bps:g} bp per side")
