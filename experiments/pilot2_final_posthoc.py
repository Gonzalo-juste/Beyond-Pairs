"""Pilot 2, AFTER the holdout run (exploratory, changes nothing): is robust - nominal a real difference?"""
import json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pilot2_lib import ROOT, as_series, load_panels, stats
from pilot2_strategy import run_strategy
from beyond_pairs.pilot import hac_t
RULE = json.load(open(ROOT / "research" / "pilot2_rule.json"))
spec = {k: RULE[k] for k in ["asset_classes", "rules", "target_risk", "max_leverage"]}
nominal = {**spec, "rules": [{**r, "rho": 0.0} for r in RULE["rules"] if r["rho"] == 0.5]}
for tag, cost in [("full", "5 bp"), ("full_bps1", "1 bp")]:
    panels = load_panels(tag)
    r = run_strategy(panels, spec)[0]; n = run_strategy(panels, nominal)[0]
    b = pd.DataFrame({k: as_series(g, g["base"]["B basket z"]["ret"]) for k, g in panels.items()}).sort_index().mean(axis=1)
    a = pd.DataFrame({k: as_series(g, g["base"]["A pairs"]["ret"]) for k, g in panels.items()}).sort_index().mean(axis=1)
    for period, sl in [("development", slice(None, "2022-12-31")), ("holdout", slice("2023-01-01", None))]:
        vol = lambda x: 100 * np.sqrt(252) * x.loc[sl].std()
        print(f"{cost} {period:<12} robust - nominal: t {hac_t((r - n).loc[sl].dropna().values):+.2f} | robust - B: t {hac_t((r - b).loc[sl].dropna().values):+.2f} | "
              f"robust - A: t {hac_t((r - a).loc[sl].dropna().values):+.2f} | ann. vol %: robust {vol(r):.2f}, nominal {vol(n):.2f}, B {vol(b):.2f}, A {vol(a):.2f}")
    for y in [2023, 2024, 2025, 2026]:
        print(f"   {cost} {y}: robust Sharpe {stats(r.loc[str(y)])['sharpe']:+.2f}, nominal {stats(n.loc[str(y)])['sharpe']:+.2f}, B {stats(b.loc[str(y)])['sharpe']:+.2f}, A {stats(a.loc[str(y)])['sharpe']:+.2f}")
