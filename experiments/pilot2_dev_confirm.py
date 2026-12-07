"""Pilot 2 development: does CONFIRMED cointegration help?  (data cut at 31 Dec 2022)

For every refit block, two extra features from the trailing 1,000-day window only:
  confirm_p  estimate the spreads on the first 700 days, then ADF-test them on the last
             300 days (which that estimate never saw). Small p = the relationship held.
  streak     number of consecutive earlier refits (same group) that also had rank >= 1.
"""
import sys, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
from statsmodels.tsa.stattools import adfuller
warnings.filterwarnings("ignore")
from pilot2_lib import ROOT, load_panels
sys.path.insert(0, str(ROOT / "src"))
from pilot import WINDOW, rank_and_B
pd.set_option("display.width", 250)
F = lambda v: f"{v:.2f}"
panels = load_panels("dev")

feats = []
for name, g in panels.items():
    P, b = g["P"], g["blocks"]
    streak = 0
    for row in b.itertuples(index=False):
        s = row.block
        H = P[s - WINDOW : s]
        r, B = rank_and_B(H[:700])
        p = np.nan
        if r > 0:
            U = H[700:] @ B
            p = max(adfuller(U[:, q], maxlag=1, autolag=None)[1] for q in range(r))  # every spread must hold
        feats.append({"group": name, "block": s, "confirm_p": p, "streak": streak})
        streak = streak + 1 if row.rank > 0 else 0
Fz = pd.DataFrame(feats)
Fz.to_csv(ROOT / "results" / "pilot2_dev_block_features.csv", index=False)

out = []
for name, g in panels.items():
    s = g["sig"]
    if not len(s): continue
    s = s[(s["T"] == 10) & (s.rho == 0.5) & (s.t % 10 == 0)]
    out.append(s.assign(group=name, asset_class=g["asset_class"], date=g["dates"][s.t.values]))
d = pd.concat(out).merge(Fz, on=["group", "block"])
d = d[norm.cdf(d.z) >= 0.6]
d["win"] = d.net > 0

def table(d, by):
    t = d.groupby(by, observed=True, dropna=False).agg(
        n=("net", "size"), win=("win", "mean"), edge_bp=("edge", lambda v: 1e4 * v.mean()),
        gross_bp=("gross", lambda v: 1e4 * v.mean()), net_bp=("net", lambda v: 1e4 * v.mean()),
        t_net=("net", lambda v: v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 2 else np.nan))
    return t.to_string(float_format=F)

print("Signals: T = 10, rho = 0.5, P >= 0.6, one per 10 days per group\n")
print("A. By out-of-sample confirmation p-value (NaN = first 700 days showed no relationship)")
print(table(d, pd.cut(d.confirm_p, [0, 0.01, 0.05, 0.2, 1.0], include_lowest=True)))
print("\nB. By streak of earlier cointegrated refits")
print(table(d, pd.cut(d.streak, [-1, 0, 2, 5, 10, 100])))
print("\nC. Both: confirmed (p < 0.05) and streak >= 3, split by period")
sel = d[(d.confirm_p < 0.05) & (d.streak >= 3)]
print(table(sel, sel.date.dt.year <= 2018).replace("False", "2019-22").replace("True ", "2014-18"))
print("\nD. Confirmed (p < 0.05) and streak >= 3, by asset class")
print(table(sel, "asset_class"))
print("\nE. Confirmed and streak >= 3, without stocks/ETFs whose spread is tiny: by predicted edge")
print(table(sel, pd.cut(1e4 * sel.edge, [0, 25, 50, 100, 200, 1e9])))
