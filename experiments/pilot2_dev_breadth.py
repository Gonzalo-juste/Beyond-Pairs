"""Pilot 2 development: does the Sharpe ratio grow with the number of groups? (data cut at 31 Dec 2022)"""
import itertools, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
from pilot2_lib import ROOT, load_panels, sharpe
from pilot2_strategy import run_strategy
NC = ["stocks", "equity ETFs", "metal ETFs", "bond ETFs", "currency ETFs"]
RULES = [{"T": T, "rho": r, "p_enter": p} for T, r, p in itertools.product([5, 10], [0.5, 1.0], [0.6, 0.7, 0.8, 0.9])]
rng = np.random.default_rng(0)
rows = []
for tag, cost in [("dev", "5 bp"), ("dev_bps1", "1 bp")]:
    _, R, _ = run_strategy(load_panels(tag), {"asset_classes": NC, "rules": RULES, "target_risk": None})
    R = R.fillna(0.0)
    C = R.corr().values
    off = C[np.triu_indices_from(C, 1)]
    per = R.apply(sharpe)
    print(f"{cost}: {R.shape[1]} groups | Sharpe of a single group: mean {per.mean():.2f}, median {per.median():.2f}, "
          f"share positive {np.mean(per > 0):.0%} | average correlation between groups {np.nanmean(off):+.3f}")
    for n in [1, 2, 5, 10, 20, 40, 57]:
        s = [sharpe(R.iloc[:, rng.choice(R.shape[1], n, replace=False)].mean(axis=1)) for _ in range(400 if n < 57 else 1)]
        rows.append({"cost": cost, "groups": n, "mean_sharpe": np.mean(s), "p10": np.percentile(s, 10), "p90": np.percentile(s, 90),
                     "sqrt_law": per.mean() * np.sqrt(n)})
S = pd.DataFrame(rows); S.to_csv(ROOT / "results" / "pilot2_dev_breadth.csv", index=False)
print(S.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
