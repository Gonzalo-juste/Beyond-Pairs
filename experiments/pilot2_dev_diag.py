"""Pilot 2 development diagnostics (data cut at 31 Dec 2022). Exploratory, all recorded."""
import itertools, sys, warnings
import numpy as np, pandas as pd
from scipy.stats import norm
warnings.filterwarnings("ignore")
from pilot2_lib import ROOT, baseline, load_panels, portfolio, sharpe, stats
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
F = lambda v: f"{v:.2f}"
FIT_END = "2018-12-31"
panels = load_panels("dev")

def run(rule):
    r, R, tr = portfolio(panels, rule)
    fit, val = stats(r.loc[:FIT_END]), stats(r.loc["2019-01-01":])
    n = len(tr)
    net = tr.net.astype(float) if n else pd.Series(dtype=float)
    return {"trades": n, "win": float((net > 0).mean()) if n else np.nan,
            "pred": float(norm.cdf(tr.z.astype(float)).mean()) if n else np.nan,
            "net_bp": 1e4 * net.mean() if n else np.nan,
            "fit": fit["sharpe"], "fit_t": fit["t"], "val": val["sharpe"], "val_t": val["t"],
            "all": sharpe(r), "all_t": stats(r)["t"]}, r, R, tr

print("1. Selective region (p >= 0.9 and beyond), all asset classes")
rows = []
for T, rho, p in itertools.product([5, 10, 20], [0.0, 0.5, 1.0, 2.0], [0.9, 0.95, 0.975]):
    rows.append({"T": T, "rho": rho, "p": p, **run({"T": T, "rho": rho, "p_enter": p})[0]})
S = pd.DataFrame(rows); print(S.to_string(index=False, float_format=F))
S.to_csv(ROOT / "results" / "pilot2_dev_selective.csv", index=False)

print("\n2. Is a group's performance persistent? Sharpe 2014-18 vs 2019-22 across groups")
for label, R in [("B basket z", baseline(panels, "B basket z")[1]),
                 ("C prob (T10, p.6)", portfolio(panels, {"T": 10, "rho": 0.0, "p_enter": 0.6})[1]),
                 ("D robust (T10, rho.5, p.6)", portfolio(panels, {"T": 10, "rho": 0.5, "p_enter": 0.6})[1])]:
    R = R.drop(columns=[c for c in R if c.startswith("Crypto")])
    a = R.loc[:FIT_END].apply(sharpe); b = R.loc["2019-01-01":].apply(sharpe)
    print(f"  {label:<28} correlation across {len(a)} groups: {a.corr(b):+.2f}   (rank corr {a.corr(b, method='spearman'):+.2f})")

print("\n3. How much of the predicted move shows up? (T = 10, rho = 0, one signal per 10 days, P >= 0.6)")
d = pd.read_pickle(ROOT / "results" / "pilot2_dev_signals.pkl")  # rho 0.5 panel; rebuild rho 0 here
out = []
for name, g in panels.items():
    s = g["sig"]
    if not len(s): continue
    s = s[(s["T"] == 10) & (s.rho == 0.0) & (s.t % 10 == 0)]
    out.append(s.assign(asset_class=g["asset_class"], group=name))
d0 = pd.concat(out); d0 = d0[norm.cdf(d0.z) >= 0.6]
for c, x in list(d0.groupby("asset_class")) + [("ALL", d0)]:
    slope = float((x.edge * x.gross).sum() / (x.edge ** 2).sum())
    print(f"  {c:<14} n {len(x):>5}  predicted {1e4*x.edge.mean():7.1f} bp  realised gross {1e4*x.gross.mean():+7.1f} bp  "
          f"share realised (slope) {slope:+.3f}  gross t {x.gross.mean()/(x.gross.std(ddof=1)/np.sqrt(len(x))):+.1f}")
