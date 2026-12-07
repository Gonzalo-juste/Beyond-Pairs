"""Pilot 2 final test of the frozen strategy (research/pilot2_rule.json).

  download2   adjusted closes for the extra groups (deviation D1), counts only
  build       full-period panels for every group at 5 bp (crypto skipped) and at 1 bp
  report      the holdout result, run once

Run:  .venv/bin/python experiments/pilot2_final.py download2|build|report
"""

from __future__ import annotations

import json
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import norm

warnings.filterwarnings("ignore")
from pilot2_lib import PANEL, ROOT, as_series, load_panels, sharpe, stats  # noqa: E402
from pilot2_strategy import run_strategy  # noqa: E402

sys.path.insert(0, str(ROOT / "experiments"))
from beyond_pairs.pilot import MAX_MISSING, WINDOW, account_prop, pilot_basket, pilot_pairs  # noqa: E402
from beyond_pairs.pilot2 import END, START, UNIVERSE, signal_panel  # noqa: E402
from beyond_pairs.pilot2_universe2 import UNIVERSE2  # noqa: E402

RAW = ROOT / "data" / "raw2"
OUT = ROOT / "results"
ALL = {**UNIVERSE, **UNIVERSE2}
RULE = json.load(open(ROOT / "research" / "pilot2_rule.json"))
H0, H1 = RULE["holdout"]
DEV_END = "2022-12-31"


def download2():
    import time

    import yfinance as yf

    from run_pilot import _system_dns_session

    have = set(pd.read_csv(RAW / "equity.csv", index_col=0, nrows=1).columns)
    tickers = sorted({t for _, g in UNIVERSE2.values() for t in g} - have)
    end_excl = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    parts = []
    for i in range(0, len(tickers), 100):
        parts.append(yf.download(tickers[i : i + 100], start=START, end=end_excl, auto_adjust=True, progress=False,
                                 session=_system_dns_session())["Close"])
        time.sleep(3)
    df = pd.concat(parts, axis=1)
    df.to_csv(RAW / "equity2.csv")
    days = df.notna().sum()
    print(f"{df.shape[1]} new tickers x {df.shape[0]} days, {df.index.min().date()} to {df.index.max().date()}")
    print("tickers with under 99% of days:", days[days < 0.99 * len(df)].to_dict())


def load_equity() -> pd.DataFrame:
    a = pd.read_csv(RAW / "equity.csv", index_col=0, parse_dates=True)
    b = pd.read_csv(RAW / "equity2.csv", index_col=0, parse_dates=True)
    return a.join(b[[c for c in b if c not in a]], how="outer")


def _one(args):
    name, bps, tag = args
    asset_class, tickers = ALL[name]
    raw = load_equity()
    if any(t not in raw or raw[t].notna().sum() == 0 for t in tickers):
        return name, "dropped: missing data"
    sub = raw[tickers]
    prices = sub.dropna()
    if 1 - len(prices) / int(sub.notna().any(axis=1).sum()) > MAX_MISSING or len(prices) < WINDOW + 300:
        return name, "dropped: missing data"
    P = prices.values
    sig, blocks = signal_panel(P, bps, Ts=(5, 10), rhos=(0.0, 0.5, 1.0))
    base = {}
    for arm, fn in [("A pairs", pilot_pairs), ("B basket z", pilot_basket)]:
        X, tr = fn(P, bps=bps)
        base[arm] = {"ret": account_prop(P, X, WINDOW, bps).ret.values, "n_trades": len(tr)}
    (PANEL / tag).mkdir(parents=True, exist_ok=True)
    pickle.dump({"name": name, "asset_class": asset_class, "tickers": tickers, "bps": bps, "dates": prices.index,
                 "P": P, "sig": sig, "blocks": blocks, "base": base}, open(PANEL / tag / f"{name}.pkl", "wb"))
    return name, f"ok: {len(P)} days"


def build():
    names = [n for n, (c, _) in ALL.items() if c != "crypto"]
    for bps, tag in [(5.0, "full"), (1.0, "full_bps1")]:
        with ProcessPoolExecutor(8) as ex:
            res = list(ex.map(_one, [(n, bps, tag) for n in names]))
        dropped = [n for n, m in res if not m.startswith("ok")]
        print(f"{tag}: built {len(res) - len(dropped)} groups; dropped for missing data: {dropped}", flush=True)


# --------------------------------------------------------------------------- report
def line(r: pd.Series) -> dict:
    return {k: stats(r)[k] for k in ["sharpe", "t", "ann_ret_pct", "max_dd_pct"]}


def verdict(st: dict) -> str:
    if st["sharpe"] > 0 and st["t"] > 2:
        return "WORKS"
    return "promising, not proven" if st["sharpe"] > 0.5 else "does not work"


def report():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    F = lambda v: f"{v:.2f}"  # noqa: E731
    spec = {k: RULE[k] for k in ["asset_classes", "rules", "target_risk", "max_leverage"]}
    nominal = {**spec, "rules": [{**r, "rho": 0.0} for r in RULE["rules"] if r["rho"] == 0.5]}
    summary, by_class, groups_out, curves = [], [], [], {}
    import os

    t5, t1 = os.environ.get("PILOT2_DRYRUN_TAGS", "full,full_bps1").split(",")  # dry run on development-only panels
    for tag, cost in [(t5, "5 bp (primary)"), (t1, "1 bp (secondary)")]:
        panels = {n: g for n, g in load_panels(tag).items() if g["asset_class"] != "crypto"}
        orig = [n for n in panels if n in UNIVERSE]
        new = [n for n in panels if n in UNIVERSE2]
        _, R, tr = run_strategy(panels, spec)
        _, Rn, trn = run_strategy(panels, nominal)
        RA = pd.DataFrame({n: as_series(g, g["base"]["A pairs"]["ret"]) for n, g in panels.items()}).sort_index()
        RB = pd.DataFrame({n: as_series(g, g["base"]["B basket z"]["ret"]) for n, g in panels.items()}).sort_index()
        arms = {"Frozen strategy (robust ensemble)": R, "Nominal ensemble (rho = 0)": Rn, "A pairs": RA, "B basket z": RB}
        sets = {"all groups": list(panels), "original 57": orig, f"new {len(new)}": new}
        for arm, X in arms.items():
            for sname, names in sets.items():
                r = X[names].mean(axis=1)
                d, h = line(r.loc[:DEV_END]), line(r.loc[H0:H1])
                summary.append({"cost": cost, "arm": arm, "groups": f"{sname} ({len(names)})",
                                "dev_sharpe": d["sharpe"], "dev_t": d["t"], "hold_sharpe": h["sharpe"], "hold_t": h["t"],
                                "hold_ann_ret_pct": h["ann_ret_pct"], "hold_max_dd_pct": h["max_dd_pct"],
                                "verdict": verdict(h) if arm.startswith("Frozen") else ""})
            curves[(cost, arm)] = X.mean(axis=1)
        classes = {}
        for n, g in panels.items():
            classes.setdefault(g["asset_class"], []).append(n)
        for c, names in classes.items():
            r = R[names].mean(axis=1)
            d, h = line(r.loc[:DEV_END]), line(r.loc[H0:H1])
            by_class.append({"cost": cost, "class": c, "groups": len(names), "dev_sharpe": d["sharpe"],
                             "hold_sharpe": h["sharpe"], "hold_t": h["t"]})
        # trades and calibration (entries inside the holdout)
        for label, t_ in [("Frozen strategy", tr), ("Nominal ensemble", trn)]:
            t_ = t_.assign(p=norm.cdf(t_.z.astype(float)), win=t_.net.astype(float) > 0)
            for period, x in [("development", t_[t_.date <= DEV_END]), ("holdout", t_[(t_.date >= H0)])]:
                summary.append({"cost": cost, "arm": f"{label}: trades, {period}", "groups": f"n = {len(x)}",
                                "dev_sharpe": np.nan, "dev_t": np.nan, "hold_sharpe": np.nan, "hold_t": np.nan,
                                "hold_ann_ret_pct": 1e4 * x.net.astype(float).mean(), "hold_max_dd_pct": np.nan,
                                "verdict": f"predicted {x.p.mean():.0%}, won {x.win.mean():.0%}, gap {100 * (x.p.mean() - x.win.mean()):+.0f} pp"})
        for n in panels:
            groups_out.append({"cost": cost, "group": n, "class": panels[n]["asset_class"], "set": "original" if n in UNIVERSE else "new",
                               "dev_sharpe": sharpe(R[n].loc[:DEV_END]), "hold_sharpe": sharpe(R[n].loc[H0:H1])})
        if cost.startswith("5"):
            R.to_csv(OUT / "pilot2_final_daily_by_group.csv")
            # breadth in the holdout: random subsets
            rng = np.random.default_rng(0)
            Rh = R.loc[H0:H1].fillna(0.0)
            print("Breadth in the holdout (5 bp): mean Sharpe of random portfolios of N groups")
            for k in sorted({k for k in [1, 5, 20, 57, 100] if k < Rh.shape[1]} | {Rh.shape[1]}):
                s = [sharpe(Rh.iloc[:, rng.choice(Rh.shape[1], k, replace=False)].mean(axis=1)) for _ in range(300 if k < Rh.shape[1] else 1)]
                print(f"   N = {k:>3}: {np.mean(s):+.2f}")
    S, C, G = pd.DataFrame(summary), pd.DataFrame(by_class), pd.DataFrame(groups_out)
    S.to_csv(OUT / "pilot2_final_summary.csv", index=False)
    C.to_csv(OUT / "pilot2_final_by_class.csv", index=False)
    G.to_csv(OUT / "pilot2_final_groups.csv", index=False)
    print(f"\nHoldout {H0} to {H1}. Development = test days up to {DEV_END}.\n")
    print(S.to_string(index=False, float_format=F))
    print("\nFrozen strategy by asset class\n" + C.to_string(index=False, float_format=F))
    g5 = G[G.cost.str.startswith("5")]
    print(f"\nGroups with positive holdout Sharpe (5 bp): {np.mean(g5.hold_sharpe > 0):.0%} of {len(g5)}; "
          f"correlation of a group's development and holdout Sharpe: {g5.dev_sharpe.corr(g5.hold_sharpe):+.2f}")
    figure(curves)


def figure(curves):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=False)
    for ax, cost in zip(axes, ["5 bp (primary)", "1 bp (secondary)"]):
        for arm in ["Frozen strategy (robust ensemble)", "Nominal ensemble (rho = 0)", "A pairs", "B basket z"]:
            r = curves[(cost, arm)].dropna()
            ax.plot(r.index, 100 * r.cumsum(), label=arm, lw=2 if arm.startswith("Frozen") else 1)
        ax.axvline(pd.Timestamp(H0), color="k", ls="--", lw=1)
        ax.text(pd.Timestamp(H0), ax.get_ylim()[1], " holdout (never used for design)", va="top", fontsize=9)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"Costs {cost} per side: cumulative return, % of total capital")
        ax.legend(fontsize=8, loc="upper left")
    fig.suptitle("Pilot 2: frozen strategy on all groups. Left of the dashed line = development, right = holdout")
    fig.tight_layout()
    fig.savefig(OUT / "pilot2_final.png", dpi=120)
    print("\nSaved results/pilot2_final.png and pilot2_final_*.csv")


if __name__ == "__main__":
    {"download2": download2, "build": build, "report": report}[sys.argv[1]]()
