"""Pilot 2, development period only (data cut at 31 Dec 2022).

  describe   Q1-Q4 of the plan: which markets, does 'more related' help, does edge/cost help
  search     the rule grid, fitted on test days up to 2018 and checked on 2019-2022

Run:  .venv/bin/python experiments/pilot2_dev.py describe|search
"""

from __future__ import annotations

import itertools
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")
from pilot2_lib import ROOT, baseline, load_panels, portfolio, sharpe, stats  # noqa: E402

OUT = ROOT / "results"
FIT_END = "2018-12-31"
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_rows", 200)
F3 = lambda v: f"{v:.2f}"  # noqa: E731


def pooled_signals(panels, T=10, rho=0.5):
    """One candidate signal every T days per group (so outcomes don't overlap)."""
    out = []
    for name, g in panels.items():
        d = g["sig"]
        if not len(d):
            continue
        d = d[(d["T"] == T) & (d["rho"] == rho) & (d.t % T == 0)]
        out.append(d.assign(group=name, asset_class=g["asset_class"], date=g["dates"][d.t.values]))
    d = pd.concat(out, ignore_index=True)
    d["p"] = norm.cdf(d.z)
    d["ratio"] = d.edge / d.cost
    d["win"] = d.net > 0
    return d


def table(d, by):
    t = d.groupby(by, observed=True).agg(
        n=("net", "size"), pred_p=("p", "mean"), win=("win", "mean"), edge_bp=("edge", lambda v: 1e4 * v.mean()),
        gross_bp=("gross", lambda v: 1e4 * v.mean()), net_bp=("net", lambda v: 1e4 * v.mean()),
        t_net=("net", lambda v: v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 2 else np.nan))
    t["gap_pp"] = 100 * (t.pred_p - t.win)
    return t


def describe():
    panels = load_panels("dev")
    print(f"{len(panels)} groups with data. Development test period ends 2022-12-30.\n")

    # ---- Q1: which markets, per strategy
    rules = {"C prob": {"T": 10, "rho": 0.0, "p_enter": 0.6}, "D robust 0.5": {"T": 10, "rho": 0.5, "p_enter": 0.6}}
    per = {arm: baseline(panels, arm)[1] for arm in ["A pairs", "B basket z"]}
    per.update({arm: portfolio(panels, r)[1] for arm, r in rules.items()})
    rows = []
    for name, g in panels.items():
        b = g["blocks"]
        rows.append({"group": name, "class": g["asset_class"], "coint_blocks": f"{int((b['rank'] > 0).sum())}/{len(b)}",
                     **{arm: sharpe(R[name]) for arm, R in per.items()}})
    G = pd.DataFrame(rows)
    G.to_csv(OUT / "pilot2_dev_groups.csv", index=False)
    print("Q1a. Sharpe by group (development test period, net of costs)\n" + G.to_string(index=False, float_format=F3))
    cls = []
    for c, names in G.groupby("class").group:
        row = {"class": c, "groups": len(names)}
        for arm, R in per.items():
            st = stats(R[list(names)].mean(axis=1))
            row[arm] = f"{st['sharpe']:+.2f} (t {st['t']:+.1f})"
        cls.append(row)
    row = {"class": "ALL", "groups": len(G)}
    for arm, R in per.items():
        st = stats(R.mean(axis=1))
        row[arm] = f"{st['sharpe']:+.2f} (t {st['t']:+.1f})"
    cls.append(row)
    C = pd.DataFrame(cls)
    C.to_csv(OUT / "pilot2_dev_classes.csv", index=False)
    print("\nQ1b. Portfolio Sharpe by asset class (equal weight inside the class)\n" + C.to_string(index=False))

    # ---- Q2-Q4 on non-overlapping candidate signals (T = 10, rho = 0.5, P >= 0.6)
    d = pooled_signals(panels)
    e = d[d.p >= 0.6]
    print(f"\nCandidate signals with P >= 0.6: {len(e)} of {len(d)} group-days sampled")
    print("\nQ2. By cointegration strength (trace statistic / 5% critical value; 'more related' = higher)")
    print(table(e, pd.cut(e.strength, [0, 1.0, 1.1, 1.25, 1.5, 2, 100])).to_string(float_format=F3))
    print("\nQ3. By predicted gross edge / round-trip cost (margin of safety)")
    print(table(e, pd.cut(e.ratio, [0, 1.5, 2, 3, 5, 10, 1e9])).to_string(float_format=F3))
    print("\nQ3b. By predicted gross edge, in bp of capital")
    print(table(e, pd.cut(1e4 * e.edge, [0, 15, 25, 50, 100, 200, 1e9])).to_string(float_format=F3))
    print("\nQ4a. By predicted probability")
    print(table(e, pd.cut(e.p, [0.6, 0.7, 0.8, 0.9, 0.95, 1.0], include_lowest=True)).to_string(float_format=F3))
    print("\nQ4b. By asset class")
    print(table(e, "asset_class").to_string(float_format=F3))
    print("\nQ4c. By estimated half-life of the slowest spread (days)")
    print(table(e, pd.cut(e.half_life, [0, 10, 20, 40, 80, 160, 1e9])).to_string(float_format=F3))
    print("\nQ4d. By Johansen rank")
    print(table(e, "rank").to_string(float_format=F3))
    print("\nQ4e. By year")
    print(table(e, e.date.dt.year).to_string(float_format=F3))
    d.to_pickle(OUT / "pilot2_dev_signals.pkl")


def search():
    panels = load_panels("dev")
    grid = itertools.product([5, 10, 20], [0.0, 0.5, 1.0, 2.0], [0.6, 0.7, 0.8, 0.9], [None, 2, 3, 5])
    rows = []
    for T, rho, p, k in grid:
        rule = {"T": T, "rho": rho, "p_enter": p, "min_ratio": k}
        r, _, tr = portfolio(panels, rule)
        fit, val = stats(r.loc[:FIT_END]), stats(r.loc[FIT_END:].iloc[1:])
        rows.append({"T": T, "rho": rho, "p": p, "ratio": k or 0, "trades": len(tr),
                     "win": float((tr.net.astype(float) > 0).mean()) if len(tr) else np.nan,
                     "pred": float(norm.cdf(tr.z.astype(float)).mean()) if len(tr) else np.nan,
                     "fit_sharpe": fit["sharpe"], "fit_t": fit["t"], "val_sharpe": val["sharpe"], "val_t": val["t"],
                     "all_sharpe": sharpe(r)})
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "pilot2_dev_search.csv", index=False)
    print("Rule grid: fitted on test days up to 2018, checked on 2019-2022 (all asset classes)")
    print(S.sort_values("fit_sharpe", ascending=False).head(25).to_string(index=False, float_format=F3))
    print("\nAverage Sharpe by each knob (fit / validation)")
    for knob in ["T", "rho", "p", "ratio"]:
        print(S.groupby(knob)[["fit_sharpe", "val_sharpe", "trades"]].mean().to_string(float_format=F3), "\n")
    print("Correlation between fit and validation Sharpe across the grid:", round(S.fit_sharpe.corr(S.val_sharpe), 2))


if __name__ == "__main__":
    {"describe": describe, "search": search}[sys.argv[1]]()
