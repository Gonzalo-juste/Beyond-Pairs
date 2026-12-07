"""Pilot 2 development: how the result depends on the cost per side (data cut at 31 Dec 2022)."""
import warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pilot2_lib import ROOT, baseline, load_panels, portfolio, sharpe, stats
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
FIT_END = "2018-12-31"
RULES = {"C prob (T10)": {"T": 10, "rho": 0.0, "p_enter": 0.6}, "D robust 0.5 (T10)": {"T": 10, "rho": 0.5, "p_enter": 0.6},
         "C prob (T5)": {"T": 5, "rho": 0.0, "p_enter": 0.6}, "D robust 0.5 (T5)": {"T": 5, "rho": 0.5, "p_enter": 0.6}}
rows, grp = [], []
for tag, label in [("dev_bps0", "0 bp"), ("dev_bps1", "1 bp"), ("dev", "5 bp (crypto 10)")]:
    panels = load_panels(tag)
    per = {arm: baseline(panels, arm)[1] for arm in ["A pairs", "B basket z"]}
    per.update({arm: portfolio(panels, r)[1] for arm, r in RULES.items()})
    classes = {}
    for n, g in panels.items():
        classes.setdefault(g["asset_class"], []).append(n)
    classes["ALL"] = list(panels)
    classes["ALL except crypto"] = [n for n, g in panels.items() if g["asset_class"] != "crypto"]
    for c, names in classes.items():
        for arm, R in per.items():
            r = R[names].mean(axis=1)
            st, a, b = stats(r), stats(r.loc[:FIT_END]), stats(r.loc["2019-01-01":])
            rows.append({"cost": label, "class": c, "groups": len(names), "arm": arm, "sharpe": st["sharpe"], "t": st["t"],
                         "sharpe_14_18": a["sharpe"], "sharpe_19_22": b["sharpe"], "ann_ret_pct": st["ann_ret_pct"]})
    for n in panels:
        grp.append({"cost": label, "group": n, "class": panels[n]["asset_class"], **{arm: sharpe(R[n]) for arm, R in per.items()}})
S = pd.DataFrame(rows); S.to_csv(ROOT / "results" / "pilot2_dev_cost.csv", index=False)
G = pd.DataFrame(grp); G.to_csv(ROOT / "results" / "pilot2_dev_cost_groups.csv", index=False)
for arm in ["A pairs", "B basket z", "C prob (T10)", "D robust 0.5 (T10)", "C prob (T5)", "D robust 0.5 (T5)"]:
    x = S[S.arm == arm]
    t = x.pivot(index="class", columns="cost", values="sharpe").round(2).astype(str) + " (t " + x.pivot(index="class", columns="cost", values="t").round(1).astype(str) + ")"
    print(f"\n{arm}: Sharpe (HAC t), development test period, by cost per side\n" + t[["0 bp", "1 bp", "5 bp (crypto 10)"]].to_string())
x = S[(S.cost != "5 bp (crypto 10)")]
print("\nBoth halves, at 0 bp and 1 bp (Sharpe 2014-18 / 2019-22)")
x = x.assign(halves=x.sharpe_14_18.round(2).astype(str) + " / " + x.sharpe_19_22.round(2).astype(str))
print(x.pivot(index=["class", "cost"], columns="arm", values="halves").to_string())
print("\nBest and worst groups at 1 bp, D robust 0.5 (T5)")
g1 = G[G.cost == "1 bp"].sort_values("D robust 0.5 (T5)", ascending=False)
print(pd.concat([g1.head(8), g1.tail(5)]).drop(columns="cost").to_string(index=False, float_format=lambda v: f"{v:.2f}"))
