"""Pilot 2 development: ensemble and risk sizing (data cut at 31 Dec 2022)."""
import itertools, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pilot2_lib import ROOT, load_panels, stats
from pilot2_strategy import run_strategy
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
NC = ["stocks", "equity ETFs", "metal ETFs", "bond ETFs", "currency ETFs"]
fam = lambda Ts, rhos, ps: [{"T": T, "rho": r, "p_enter": p} for T, r, p in itertools.product(Ts, rhos, ps)]
FAMILIES = {
    "single: T5 rho0.5 p0.6": fam([5], [0.5], [0.6]),
    "single: T10 rho0.5 p0.6 (frozen-claims setting)": fam([10], [0.5], [0.6]),
    "ensemble nominal: T5,10 rho0 p.6-.9": fam([5, 10], [0.0], [0.6, 0.7, 0.8, 0.9]),
    "ensemble robust: T5,10 rho.5,1 p.6-.9": fam([5, 10], [0.5, 1.0], [0.6, 0.7, 0.8, 0.9]),
    "ensemble robust T5 only: rho.5,1 p.6-.9": fam([5], [0.5, 1.0], [0.6, 0.7, 0.8, 0.9]),
}
rows = []
for tag in ["dev", "dev_bps1"]:
    panels = load_panels(tag)
    risk = pd.concat([g["sig"].assign(c=g["asset_class"]) for g in panels.values() if len(g["sig"])])
    risk = risk[(risk["T"] == 5) & (risk.rho == 0.5)]
    if tag == "dev":
        print("Predicted 5-day risk per unit of capital, by class (median, %):")
        print((100 * risk.groupby("c").risk.median()).round(2).to_string(), "\n")
    for (label, rules), (tr_, cap) in itertools.product(FAMILIES.items(), [(None, None), (0.01, 3), (0.01, 5), (0.01, 10)]):
        spec = {"asset_classes": NC, "rules": rules, "target_risk": tr_, "max_leverage": cap}
        r, R, tr = run_strategy(panels, spec)
        a, b, c = stats(r.loc[:"2018-12-31"]), stats(r.loc["2019-01-01":]), stats(r)
        rows.append({"cost": "5 bp" if tag == "dev" else "1 bp", "family": label, "sizing": "1 unit" if tr_ is None else f"risk 1%, cap {cap}x",
                     "s_14_18": a["sharpe"], "s_19_22": b["sharpe"], "sharpe": c["sharpe"], "t": c["t"],
                     "ann_ret_pct": c["ann_ret_pct"], "max_dd_pct": c["max_dd_pct"],
                     "avg_scale": float(tr.scale.mean()) if len(tr) else np.nan})
S = pd.DataFrame(rows); S.to_csv(ROOT / "results" / "pilot2_dev_design.csv", index=False)
print(S.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
