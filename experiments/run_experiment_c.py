"""Experiment C: out-of-sample backtest of the four strategies (plan section 10C).

    A  two-asset z-score pairs            (also a rolling-60-day z variant)
    B  N-asset basket, z-score signals
    C  probability-based selection         trade if Phi(Z) >= 0.6, hold T = 10 days
    D  robust probability-based selection  same with Z_R; rho = 0.5 is the HEADLINE
                                           (fixed in advance: it was the calibrated
                                           value in the probability-engine study),
                                           rho = 1 and 2 are sensitivity only

B vs A = value of going beyond pairs; C vs B = value of probability decisions;
D vs C = value of robustness.

Markets (300 each, seeds 1001-1300, never used before):
    homogeneous, slow, very slow  (Experiment B)
    regime: homogeneous until day 1250 (mid-test), then 'very slow'

Every strategy: walk-forward refit every 50 days, unit gross notional per position,
half-spread cost 0.02 per unit, daily P&L on capital, flat at the end.

Run:  .venv/bin/python experiments/run_experiment_c.py [n_seeds] [n_workers]
"""

from __future__ import annotations

import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from simulation import MarketParams, simulate_market  # noqa: E402
from strategies import (  # noqa: E402
    account,
    basket_zscore,
    metrics,
    pairs_zscore,
    probability_selection,
)

HOMOG = np.array([[0.90, 0.05], [0.02, 0.85]])
SLOW = np.array([[0.98, 0.05], [0.02, 0.80]])
VSLOW = np.array([[0.99, 0.03], [0.01, 0.80]])
SCENARIOS = {
    "homogeneous": dict(F=HOMOG),
    "slow": dict(F=SLOW),
    "very slow": dict(F=VSLOW),
    "regime break": dict(F=HOMOG, F_after=VSLOW, break_at=1250),
}
ARMS = ["A pairs", "A pairs (rolling z)", "B basket z", "C prob", "D robust 0.5",
        "D robust 1", "D robust 2", "C prob (p>=0.7)", "D robust 0.5 (p>=0.7)"]
MAIN = ["A pairs", "B basket z", "C prob", "D robust 0.5"]
OUT = ROOT / "results"
N_TRAIN = 1000


def run_seed(job):
    name, seed = job
    warnings.filterwarnings("ignore")
    P = simulate_market(MarketParams(seed=seed, x0=300.0, y0=200.0, **SCENARIOS[name])).prices.values
    pc, cc = {}, {}
    runs = {
        "A pairs": lambda: pairs_zscore(P, cache=pc),
        "A pairs (rolling z)": lambda: pairs_zscore(P, lookback=60, cache=pc),
        "B basket z": lambda: basket_zscore(P),
        "C prob": lambda: probability_selection(P, cache=cc),
        "D robust 0.5": lambda: probability_selection(P, rho=0.5, seed=seed, cache=cc),
        "D robust 1": lambda: probability_selection(P, rho=1.0, seed=seed, cache=cc),
        "D robust 2": lambda: probability_selection(P, rho=2.0, seed=seed, cache=cc),
        "C prob (p>=0.7)": lambda: probability_selection(P, p_enter=0.7, cache=cc),
        "D robust 0.5 (p>=0.7)": lambda: probability_selection(P, rho=0.5, p_enter=0.7, seed=seed, cache=cc),
    }
    rows, trades, daily = [], [], {}
    for arm, fn in runs.items():
        X, tr = fn()
        d = account(P, X, N_TRAIN)
        rows.append({"scenario": name, "seed": seed, "arm": arm, **metrics(d, tr)})
        daily[arm] = d.ret.values
        if "p_pred" in tr:
            trades.append(tr.assign(scenario=name, seed=seed, arm=arm, win=tr.pnl > 0)
                          [["scenario", "seed", "arm", "entry", "p_pred", "p_nominal", "pnl", "win"]])
        elif "pair" in tr and len(tr):
            rows[-1]["main_pair"] = tr.pair.mode().iloc[0]
    return rows, trades, name, daily


def study(n_seeds, n_workers):
    jobs = [(name, 1000 + s) for name in SCENARIOS for s in range(1, n_seeds + 1)]
    rows, trades = [], []
    cum = {name: {arm: 0.0 for arm in ARMS} for name in SCENARIOS}
    t0 = time.time()
    with ProcessPoolExecutor(n_workers) as ex:
        for k, (r, tr, name, daily) in enumerate(ex.map(run_seed, jobs, chunksize=4), 1):
            rows += r
            trades += tr
            for arm, x in daily.items():
                cum[name][arm] = cum[name][arm] + x / n_seeds
            if k % 100 == 0:
                print(f"  {k}/{len(jobs)} markets ({time.time() - t0:.0f}s)", flush=True)
    return pd.DataFrame(rows), pd.concat(trades, ignore_index=True), cum


def compare(res: pd.DataFrame) -> pd.DataFrame:
    """Seed-paired differences in Sharpe for the plan's three questions (+ sensitivity)."""
    pairs = [("B basket z", "A pairs", "beyond pairs (B - A)"),
             ("B basket z", "A pairs (rolling z)", "beyond pairs, vs rolling-z pairs"),
             ("C prob", "B basket z", "probability decisions (C - B)"),
             ("D robust 0.5", "C prob", "robustness (D - C), headline rho = 0.5"),
             ("D robust 1", "C prob", "robustness, rho = 1"),
             ("D robust 2", "C prob", "robustness, rho = 2"),
             ("D robust 0.5 (p>=0.7)", "C prob (p>=0.7)", "robustness, both at p >= 0.7")]
    out = []
    for name in SCENARIOS:
        s = res[res.scenario == name].pivot(index="seed", columns="arm")
        for a, b, label in pairs:
            for m in ("sharpe", "max_dd_pct"):
                d = s[m][a] - s[m][b]
                out.append({"scenario": name, "comparison": label, "metric": m, "diff": d.mean(),
                            "t": d.mean() / (d.std(ddof=1) / np.sqrt(len(d))),
                            "share_better": float((d > 0).mean() if m == "sharpe" else (d < 0).mean())})
    return pd.DataFrame(out)


def calibration(trades: pd.DataFrame) -> pd.DataFrame:
    g = trades.groupby(["scenario", "arm"])
    return pd.DataFrame({"n": g.size(), "pred": g.p_pred.mean(), "win": g.win.mean(),
                         "gap_pp": 100 * (g.p_pred.mean() - g.win.mean()),
                         "brier": g.apply(lambda d: np.mean((d.p_pred - d.win) ** 2))}).reset_index()


def figure(res, cal_trades, cum):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    names = list(SCENARIOS)
    x = np.arange(len(names))
    for k, arm in enumerate(MAIN):
        g = res[res.arm == arm].groupby("scenario")
        m = g.sharpe.mean().loc[names]
        se = (g.sharpe.std(ddof=1) / np.sqrt(g.size())).loc[names]
        axes[0, 0].bar(x + (k - 1.5) * 0.2, m, 0.2, yerr=2 * se, capsize=2, label=arm)
        dd = g.max_dd_pct.median().loc[names]
        axes[0, 1].bar(x + (k - 1.5) * 0.2, dd, 0.2, label=arm)
    for ax, lab, title in [(axes[0, 0], "annualised Sharpe (mean over 300 markets, bars 2 s.e.)",
                            "(a) Risk-adjusted return, out of sample"),
                           (axes[0, 1], "max drawdown, % of capital (median)", "(b) Max drawdown")]:
        ax.set_xticks(x, names)
        ax.set_ylabel(lab, fontsize=8)
        ax.set_title(title)
        ax.axhline(0, color="k", lw=0.8)
        ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot([0.5, 1], [0.5, 1], "k--", lw=0.8, label="perfect")
    bins = np.linspace(0.6, 1.0, 9)
    stable = cal_trades.scenario != "regime break"
    for k, (arm, mask, ls, lab) in enumerate([
            ("C prob", stable, "-", "C prob, stable markets"),
            ("D robust 0.5", stable, "-", "D robust 0.5, stable markets"),
            ("D robust 2", stable, "-", "D robust 2, stable markets"),
            ("C prob", ~stable, "--", "C prob, regime break"),
            ("D robust 2", ~stable, "--", "D robust 2, regime break")]):
        d = cal_trades[(cal_trades.arm == arm) & mask]
        cut = pd.cut(d.p_pred, bins, include_lowest=True)
        t = d.groupby(cut, observed=True).agg(p=("p_pred", "mean"), w=("win", "mean"), n=("win", "size"))
        t = t[t.n >= 100]
        ax.plot(t.p, t.w, "o" + ls, ms=4, color=f"C{[0, 1, 2, 0, 2][k]}", label=lab)
    ax.set_xlabel("predicted probability of profit at entry")
    ax.set_ylabel("realised share of winning trades")
    ax.set_title("(c) Are the trade-entry probabilities honest?")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    days = np.arange(N_TRAIN, N_TRAIN + len(cum["regime break"]["A pairs"]))
    for arm in MAIN:
        ax.plot(days, 100 * np.cumsum(cum["regime break"][arm]), label=arm)
    ax.axvline(1250, color="k", ls=":", lw=1)
    ax.annotate("regime break:\nspread Z slows down", (1252, ax.get_ylim()[1] * 0.9), fontsize=8)
    ax.set_xlabel("day")
    ax.set_ylabel("average cumulative return, % of capital")
    ax.set_title("(d) Regime break at day 1250 (average over 300 markets)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "experiment_c.png", dpi=120)


def main(n_seeds, n_workers):
    OUT.mkdir(exist_ok=True)
    print(f"Experiment C: {len(SCENARIOS)} scenarios x {n_seeds} markets, {n_workers} workers")
    res, trades, cum = study(n_seeds, n_workers)
    res.to_csv(OUT / "experiment_c_seeds.csv", index=False)
    trades.to_csv(OUT / "experiment_c_trades.csv.gz", index=False)
    pd.DataFrame({f"{n}|{a}": v for n, d in cum.items() for a, v in d.items()}).to_csv(
        OUT / "experiment_c_avg_daily.csv", index=False)

    pd.set_option("display.width", 250)
    summ = res.groupby(["scenario", "arm"], sort=False).agg(
        sharpe=("sharpe", "mean"), ann_ret=("ann_return_pct", "mean"), ann_vol=("ann_vol_pct", "mean"),
        max_dd=("max_dd_pct", "median"), turnover=("turnover_per_year", "mean"),
        in_mkt=("time_in_market", "mean"), trades=("n_trades", "mean"), win=("trade_win", "mean"),
        hold=("avg_hold_days", "mean")).reset_index()
    summ.to_csv(OUT / "experiment_c_summary.csv", index=False)
    print("\n" + summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    cmp_ = compare(res)
    cmp_.to_csv(OUT / "experiment_c_comparisons.csv", index=False)
    print("\nPaired comparisons (Sharpe; max_dd: share_better = share of markets with smaller drawdown)")
    print(cmp_.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    cal = calibration(trades)
    cal.to_csv(OUT / "experiment_c_calibration.csv", index=False)
    print("\nTrade-entry calibration\n" + cal.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if "main_pair" in res:
        print("\nPair chosen most often:\n", res[res.arm == "A pairs"].main_pair.value_counts().head(6).to_string())
    figure(res, trades, cum)
    print("\nSaved results/experiment_c.png and experiment_c_*.csv")


def replot():
    """Redraw the figure from the saved CSVs (no re-simulation)."""
    res = pd.read_csv(OUT / "experiment_c_seeds.csv")
    trades = pd.read_csv(OUT / "experiment_c_trades.csv.gz")
    d = pd.read_csv(OUT / "experiment_c_avg_daily.csv")
    cum = {}
    for col in d.columns:
        name, arm = col.split("|")
        cum.setdefault(name, {})[arm] = d[col].values
    figure(res, trades, cum)


if __name__ == "__main__":
    if sys.argv[1:2] == ["replot"]:
        replot()
        sys.exit()
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100, int(sys.argv[2]) if len(sys.argv) > 2 else 8)
