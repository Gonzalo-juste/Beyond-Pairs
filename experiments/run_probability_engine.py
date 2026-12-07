"""Are the engine's probabilities honest? Multi-seed calibration study.

Arms (all T = 10, half-spread 0.02 per unit per side, best direction chosen daily):
  fixed  rho=0   B and VAR fitted once on the first 1,000 days
  walk   rho=0   refit every 50 days (expanding window), nominal score Z
  walk   rho=R   same, robust score Z_R with bootstrap M, for R in RHOS

For each arm: calibration table (predicted P vs realised win rate), Brier score,
and a simple trading rule "trade only if predicted P >= 0.7".

Also prints ONE worked decision (seed 42, first test day) step by step.

Run:  .venv/bin/python experiments/run_probability_engine.py [n_seeds]
Note: decisions are daily with a 10-day horizon, so neighbouring trades overlap;
treat counts as correlated, which is why many seeds are used.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from beyond_pairs.cointegration import estimate_B  # noqa: E402
from beyond_pairs.costs import round_trip_cost  # noqa: E402
from beyond_pairs.engine import brier, calibration_table, run_engine  # noqa: E402
from beyond_pairs.forecasting import fit_var1, forecast_cov, forecast_mean  # noqa: E402
from beyond_pairs.probability import best_direction, prob_profit, scores, uncertainty_ratio  # noqa: E402
from beyond_pairs.simulation import MarketParams, simulate_market  # noqa: E402
from beyond_pairs.uncertainty import bootstrap_ensemble  # noqa: E402

T = 10
RHOS = (0.0, 0.5, 1.0, 2.0)
P_TRADE = 0.7
OUT = ROOT / "results"


def worked_example() -> None:
    P = simulate_market().prices.values
    t = 1000
    B = estimate_B(P[:t])
    U = P @ B
    fit = fit_var1(U[:t])
    u = U[t]
    m = forecast_mean(fit, u, T)
    a = u - m
    V = forecast_cov(fit.F, fit.Sigma, T)
    M = bootstrap_ensemble(P[:t], B, T, 100, np.random.default_rng(0)).M(P[t])
    print("Worked decision: seed 42, day 1000, horizon T = 10")
    print(f"  spreads today u      = {np.round(u, 3)}")
    print(f"  equilibrium mu       = {np.round(fit.mu, 3)}")
    print(f"  forecast m_T         = {np.round(m, 3)}")
    print(f"  expected fall a      = u - m_T = {np.round(a, 3)}")
    print(f"  market risk V_T      = {np.round(V, 3).tolist()}")
    print(f"  estimation unc. M    = {np.round(M, 3).tolist()}")
    for rho in (0.0, 1.0):
        h, z = best_direction(a, V, B, 0.02, M, rho)
        w = B @ h
        print(
            f"  rho = {rho}: best h = {np.round(h, 3)}, positions w = B h = {np.round(w, 3)} (A, B, C, D)\n"
            f"           gross h.a = {h @ a:.3f}, cost = {round_trip_cost(w, 0.02):.3f}, "
            f"penalty = {rho * np.sqrt(h @ M @ h):.3f}, risk sd = {np.sqrt(h @ V @ h):.3f}\n"
            f"           Z_R = {z:.3f}  ->  P(profit) = {prob_profit(z):.3f}   "
            f"(u ratio = {uncertainty_ratio(h, M, V):.3f})"
        )
    print()


def run_all(n_seeds: int) -> pd.DataFrame:
    frames = []
    t0 = time.time()
    for s in range(1, n_seeds + 1):
        P = simulate_market(MarketParams(seed=s)).prices.values
        fx = run_engine(P, T=T, walk_forward=False, rhos=(0.0,), seed=s)
        fx["arm"] = "fixed rho=0"
        wf = run_engine(P, T=T, walk_forward=True, rhos=RHOS, seed=s)
        wf["arm"] = "walk rho=" + wf["rho"].map(lambda r: f"{r:g}")
        for f in (fx, wf):
            f["seed"] = s
        frames += [fx, wf]
        if s % 10 == 0:
            print(f"  {s}/{n_seeds} seeds  ({time.time() - t0:.0f}s)", flush=True)
    return pd.concat(frames, ignore_index=True)


def main(n_seeds: int) -> None:
    OUT.mkdir(exist_ok=True)
    worked_example()
    df = run_all(n_seeds)
    df.to_csv(OUT / "probability_engine_decisions.csv.gz", index=False)
    arms = ["fixed rho=0"] + [f"walk rho={r:g}" for r in RHOS]

    print(f"\n{n_seeds} seeds x {df[df.arm == arms[0]].shape[0] // n_seeds} test days per arm\n")
    print(f"{'arm':<13} {'avg predicted':>13} {'realised win':>12} {'gap':>7} {'Brier':>7}"
          f" | trade if P>={P_TRADE}: {'share':>6} {'win':>6} {'pred':>6} {'avg pnl':>8}")
    summary = []
    for arm in arms:
        g = df[df.arm == arm]
        tr = g[g.p_pred >= P_TRADE]
        row = {
            "arm": arm,
            "pred": g.p_pred.mean(),
            "win": g.win.mean(),
            "brier": brier(g),
            "trade_share": len(tr) / len(g),
            "trade_win": tr.win.mean() if len(tr) else np.nan,
            "trade_pred": tr.p_pred.mean() if len(tr) else np.nan,
            "trade_pnl": tr.pnl.mean() if len(tr) else np.nan,
        }
        summary.append(row)
        print(
            f"{arm:<13} {row['pred']:>13.3f} {row['win']:>12.3f} {row['pred'] - row['win']:>+7.3f} {row['brier']:>7.4f}"
            f" | {'':>17}{row['trade_share']:>6.2f} {row['trade_win']:>6.3f} {row['trade_pred']:>6.3f} {row['trade_pnl']:>8.3f}"
        )
    pd.DataFrame(summary).to_csv(OUT / "probability_engine_summary.csv", index=False)

    print("\nCalibration tables (only bins with >= 200 decisions):")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfect calibration")
    for arm in arms:
        tab = calibration_table(df[df.arm == arm])
        tab = tab[tab.n >= 200]
        print(f"\n  {arm}")
        print(tab.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        ax.plot(tab.predicted, tab.realised, "o-", ms=4, label=arm)
    ax.set_xlabel("predicted probability of profit")
    ax.set_ylabel("realised win rate")
    ax.set_title(f"Probability calibration, {n_seeds} synthetic markets, T = {T}")
    ax.set_xlim(0.3, 1)
    ax.set_ylim(0.3, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "probability_calibration.png", dpi=130)
    print("\nSaved results/probability_calibration.png, probability_engine_summary.csv, decisions .csv.gz")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
