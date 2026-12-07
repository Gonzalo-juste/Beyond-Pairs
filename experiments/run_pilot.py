"""Real-market pilot, following research/pilot_plan.md exactly.

Steps (run in this order):
  download     fetch adjusted daily closes 2015-2024 for every planned ticker, cache in data/raw
  eligibility  plan section 3 on the FIRST 1,000 days only; picks the 4 groups
  run          the four strategies on the chosen groups (run once), report everything

Run:  .venv/bin/python experiments/run_pilot.py download|eligibility|run
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from pilot import (  # noqa: E402
    BACKUPS,
    END,
    GROUPS,
    START,
    WINDOW,
    account_prop,
    eligibility,
    hac_t,
    pilot_basket,
    pilot_pairs,
    pilot_prob,
)
from strategies import metrics  # noqa: E402

RAW = ROOT / "data" / "raw"
OUT = ROOT / "results"
# Deviation D1 (research/pilot_plan.md section 8): second backup list, locked before checking.
BACKUPS_2 = {
    "Corporate bond ETFs": ["LQD", "VCIT", "VCSH", "VCLT"],
    "Euro-area country ETFs": ["EWG", "EWQ", "EWI", "EWP"],
    "US homebuilders": ["DHI", "LEN", "PHM", "TOL"],
    "Big pharma": ["PFE", "MRK", "JNJ", "BMY"],
}
ALL = {**GROUPS, **BACKUPS, **BACKUPS_2}
ARMS = ["A pairs", "B basket z", "C prob", "D robust 0.5"]


def _system_dns_session():
    """yfinance's HTTP library (curl_cffi) has its own DNS resolver, which fails on some
    networks ("Misformatted DNS reply"). Resolve Yahoo's hosts with the operating system
    instead and pin them. Transport only: same source, same yfinance call."""
    import socket

    from curl_cffi import requests as cr
    from curl_cffi.const import CurlOpt

    hosts = ["query1.finance.yahoo.com", "query2.finance.yahoo.com", "fc.yahoo.com",
             "finance.yahoo.com", "guce.yahoo.com", "consent.yahoo.com", "login.yahoo.com"]
    pins = []
    for h in hosts:
        try:
            pins.append(f"{h}:443:{socket.getaddrinfo(h, 443, socket.AF_INET)[0][4][0]}")
        except OSError:
            pass
    return cr.Session(impersonate="chrome", curl_options={CurlOpt.RESOLVE: pins})


def download():
    import yfinance as yf

    RAW.mkdir(parents=True, exist_ok=True)
    tickers = sorted({t for g in ALL.values() for t in g})
    end_exclusive = (pd.Timestamp(END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    df = yf.download(tickers, start=START, end=end_exclusive, auto_adjust=True, progress=False,
                     session=_system_dns_session())["Close"]
    df.to_csv(RAW / "adjusted_close.csv")
    print(f"saved {df.shape[1]} tickers x {df.shape[0]} days to data/raw/adjusted_close.csv")
    print("first / last date:", df.index.min().date(), df.index.max().date())
    print("days with a price, per ticker:\n" + df.notna().sum().to_string())


def group_prices(raw: pd.DataFrame, tickers):
    sub = raw[tickers]
    any_day = sub.notna().any(axis=1)
    common = sub.dropna()
    missing = 1 - len(common) / int(any_day.sum())
    return common, missing


def choose_groups():
    raw = pd.read_csv(RAW / "adjusted_close.csv", index_col=0, parse_dates=True)
    checked, chosen = [], {}
    primaries = list(GROUPS)
    # All primaries are checked; backups only in order, and only while fewer than 4 qualify.
    for name, tickers in list(GROUPS.items()) + list(BACKUPS.items()) + list(BACKUPS_2.items()):
        if name not in primaries and len(chosen) == 4:
            break
        missing_cols = [t for t in tickers if t not in raw or raw[t].notna().sum() == 0]
        if missing_cols:
            res = {"missing_share": 1.0, "data_ok": False, "eligible": False, "rank_first_window": None}
        else:
            prices, miss = group_prices(raw, tickers)
            res = eligibility(prices, miss)  # looks at the first 1,000 days only
        res = {"group": name, "tickers": tickers, "backup": name not in primaries, **res}
        checked.append(res)
        if res["eligible"]:
            chosen[name] = tickers
    return checked, chosen


def run_eligibility():
    checked, chosen = choose_groups()
    for c in checked:
        print(f"{c['group']:<24} {', '.join(c['tickers']):<22} missing {c['missing_share']:.2%}  "
              f"rank (first {WINDOW} days) = {c['rank_first_window']}  ->  {'ELIGIBLE' if c['eligible'] else 'not eligible'}")
    print("\nChosen groups:", list(chosen))
    OUT.mkdir(exist_ok=True)
    json.dump({"checked": checked, "chosen": chosen}, open(OUT / "pilot_eligibility.json", "w"), indent=2, default=str)


def run():
    elig = json.load(open(OUT / "pilot_eligibility.json"))
    raw = pd.read_csv(RAW / "adjusted_close.csv", index_col=0, parse_dates=True)
    rows, daily, trades, blocks = [], {}, [], []
    for name, tickers in elig["chosen"].items():
        prices, _ = group_prices(raw, tickers)
        P = prices.values
        dates = prices.index
        cache, ranks, log = {}, [], []
        runs = {
            "A pairs": lambda: pilot_pairs(P),
            "B basket z": lambda: pilot_basket(P, ranks=ranks),
            "C prob": lambda: pilot_prob(P, cache=cache, log=log),
            "D robust 0.5": lambda: pilot_prob(P, rho=0.5, seed=1, cache=cache),
        }
        for arm, fn in runs.items():
            X, tr = fn()
            d = account_prop(P, X, WINDOW)
            rows.append({"group": name, "arm": arm, **metrics(d, tr)})
            daily[(name, arm)] = pd.Series(d.ret.values, index=dates[WINDOW:])
            if "p_pred" in tr:
                trades.append(tr.assign(group=name, arm=arm, win=tr.pnl > 0))
        blocks += [{"group": name, **b, "date": str(dates[b["block"]].date())} for b in log]
        print(f"  {name}: test {dates[WINDOW].date()} to {dates[-1].date()} ({len(P) - WINDOW} days); "
              f"Johansen rank per block: {pd.Series(ranks).value_counts().sort_index().to_dict()}", flush=True)

    res = pd.DataFrame(rows)
    groups = list(elig["chosen"])
    EW = f"EQUAL-WEIGHT ({len(groups)} groups)"
    need = int(np.ceil(0.75 * len(groups)))  # D1: 4 -> 3, 3 -> 3, 2 -> 2
    ew = {arm: pd.concat([daily[(g, arm)] for g in groups], axis=1).mean(axis=1) for arm in ARMS}
    for arm in ARMS:
        r = ew[arm]
        res.loc[len(res)] = {"group": EW, "arm": arm,
                             "sharpe": np.sqrt(252) * r.mean() / r.std(ddof=1),
                             "ann_return_pct": 100 * 252 * r.mean(), "ann_vol_pct": 100 * np.sqrt(252) * r.std(ddof=1),
                             "max_dd_pct": 100 * float((np.maximum.accumulate(np.r_[0, r.cumsum()])[1:] - r.cumsum()).max())}
    comps = []
    for a, b, label in [("B basket z", "A pairs", "B - A (beyond pairs)"),
                        ("C prob", "B basket z", "C - B (probability decisions)"),
                        ("D robust 0.5", "C prob", "D - C (robustness)")]:
        per_group = {}
        for g in groups:
            diff = daily[(g, a)] - daily[(g, b)]
            per_group[g] = (np.sqrt(252) * daily[(g, a)].mean() / daily[(g, a)].std(ddof=1)
                            - np.sqrt(252) * daily[(g, b)].mean() / daily[(g, b)].std(ddof=1), hac_t(diff))
        d_ew = ew[a] - ew[b]
        sharpe_diff_ew = (np.sqrt(252) * ew[a].mean() / ew[a].std(ddof=1)) - (np.sqrt(252) * ew[b].mean() / ew[b].std(ddof=1))
        same_sign = sum(np.sign(v[0]) == np.sign(sharpe_diff_ew) for v in per_group.values())
        t_ew = hac_t(d_ew)
        comps.append({"comparison": label, "ew_sharpe_diff": sharpe_diff_ew, "ew_ret_diff_hac_t": t_ew,
                      "groups_same_sign": f"{same_sign} of {len(groups)} (need {need})",
                      "verdict": "supported" if (abs(t_ew) > 2 and same_sign >= need and np.sign(t_ew) == np.sign(sharpe_diff_ew))
                      else "not established",
                      **{f"{g}: dSharpe (t)": f"{v[0]:+.2f} ({v[1]:+.1f})" for g, v in per_group.items()}})
    comps = pd.DataFrame(comps)
    tr = pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()
    cal = tr.groupby(["group", "arm"]).agg(n=("win", "size"), pred=("p_pred", "mean"), win=("win", "mean")).reset_index()
    cal["gap_pp"] = 100 * (cal.pred - cal.win)
    allcal = tr.groupby("arm").agg(n=("win", "size"), pred=("p_pred", "mean"), win=("win", "mean")).reset_index()
    allcal["gap_pp"] = 100 * (allcal.pred - allcal.win)

    res.to_csv(OUT / "pilot_summary.csv", index=False)
    comps.to_csv(OUT / "pilot_comparisons.csv", index=False)
    cal.to_csv(OUT / "pilot_calibration.csv", index=False)
    pd.DataFrame(blocks).to_csv(OUT / "pilot_blocks.csv", index=False)
    pd.DataFrame({f"{g}|{a}": s for (g, a), s in daily.items()}).to_csv(OUT / "pilot_daily.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    cols = ["group", "arm", "sharpe", "ann_return_pct", "ann_vol_pct", "max_dd_pct", "n_trades", "trade_win", "time_in_market"]
    print("\n" + res[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\n" + comps.T.to_string(header=False))
    print("\nTrade-entry calibration (C and D)\n" + cal.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nAll groups pooled\n" + allcal.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    figure(groups, daily, res, allcal, tr, EW)


def figure(groups, daily, res, allcal, tr, EW):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    for ax, g in zip(axes.flat[:4], groups):
        for arm in ARMS:
            s = daily[(g, arm)]
            ax.plot(s.index, 100 * s.cumsum(), label=arm)
        ax.set_title(g, fontsize=10)
        ax.set_ylabel("cumulative return, % of capital", fontsize=8)
        ax.axhline(0, color="k", lw=0.6)
        ax.legend(fontsize=7)
    ax = axes.flat[4]
    x = np.arange(len(groups) + 1)
    labels = groups + [EW]
    for k, arm in enumerate(ARMS):
        vals = [res[(res.group == g) & (res.arm == arm)].sharpe.iloc[0] for g in labels]
        ax.bar(x + (k - 1.5) * 0.2, vals, 0.2, label=arm)
    ax.set_xticks(x, [lab.replace(" ", "\n", 1) for lab in labels], fontsize=7)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("annualised Sharpe (test period)")
    ax.set_title("Sharpe by group", fontsize=10)
    ax.legend(fontsize=7)
    ax = axes.flat[5]
    ax.plot([0.5, 1], [0.5, 1], "k--", lw=0.8, label="perfect")
    bins = np.linspace(0.6, 1.0, 5)
    for arm in ["C prob", "D robust 0.5"]:
        d = tr[tr.arm == arm]
        t = d.groupby(pd.cut(d.p_pred, bins, include_lowest=True), observed=True).agg(
            p=("p_pred", "mean"), w=("win", "mean"), n=("win", "size"))
        t = t[t.n >= 20]
        ax.plot(t.p, t.w, "o-", label=f"{arm} (n = {len(d)})")
    ax.set_xlabel("predicted probability of profit at entry")
    ax.set_ylabel("realised share of winning trades")
    ax.set_title("Are the probabilities honest on real data?", fontsize=10)
    ax.legend(fontsize=7)
    fig.suptitle("Real-market pilot (pre-registered): test period after the first 1,000 days, costs 5 bp per side")
    fig.tight_layout()
    fig.savefig(OUT / "pilot.png", dpi=120)
    print("\nSaved results/pilot.png and pilot_*.csv")


if __name__ == "__main__":
    {"download": download, "eligibility": run_eligibility, "run": run}[sys.argv[1]]()
