"""Pilot 2 development: the rule grid without crypto, at 5 bp and 1 bp (data cut at 31 Dec 2022)."""
import itertools, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pilot2_lib import ROOT, load_panels, portfolio, stats
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
NC = ["stocks", "equity ETFs", "metal ETFs", "bond ETFs", "currency ETFs"]
for tag, Ts, rhos in [("dev", [5, 10, 20], [0.0, 0.5, 1.0, 2.0]), ("dev_bps1", [5, 10], [0.0, 0.5, 1.0])]:
    panels = load_panels(tag)
    rows = []
    for T, rho, p in itertools.product(Ts, rhos, [0.6, 0.7, 0.8, 0.9]):
        r, R, tr = portfolio(panels, {"T": T, "rho": rho, "p_enter": p, "asset_classes": NC})
        r = R[[n for n, g in panels.items() if g["asset_class"] in NC]].mean(axis=1)
        a, b, c = stats(r.loc[:"2018-12-31"]), stats(r.loc["2019-01-01":]), stats(r)
        net = tr.net.astype(float)
        rows.append({"T": T, "rho": rho, "p": p, "trades": len(tr), "win": (net > 0).mean(), "net_bp": 1e4 * net.mean(),
                     "s_14_18": a["sharpe"], "s_19_22": b["sharpe"], "sharpe": c["sharpe"], "t": c["t"], "max_dd": c["max_dd_pct"]})
    S = pd.DataFrame(rows); S.to_csv(ROOT / "results" / f"pilot2_{tag}_nocrypto_grid.csv", index=False)
    print(f"\n=== {tag}: 57 groups without crypto ===")
    print(S.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("share of rules with both halves > 0:", round(((S.s_14_18 > 0) & (S.s_19_22 > 0)).mean(), 2),
          "| mean Sharpe:", round(S.sharpe.mean(), 2), "| corr of halves:", round(S.s_14_18.corr(S.s_19_22), 2))
    print(S.groupby("T")[["s_14_18", "s_19_22", "sharpe"]].mean().round(2).to_string())
    print(S.groupby("rho")[["s_14_18", "s_19_22", "sharpe"]].mean().round(2).to_string())
