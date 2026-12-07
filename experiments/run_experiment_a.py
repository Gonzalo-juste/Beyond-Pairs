"""Experiment A, phase 1: can we recover the truth from prices alone?

Steps (train = first 1,000 days, test = last 500; nothing is fitted on test):
  1. Simulate the 4-asset market (seed 42).
  2. Show that every pair fails a cointegration test (pairs miss it).
  3. Johansen on train: rank and cointegrating vectors vs the truth.
  4. Build the estimated spreads; check they're stationary in train AND test.
  5. Fit VAR(1) on the train spreads; compare with the true F, Sigma.
  6. Out-of-sample forecast check: are (U_{t+T} - m_T) / sd_T ~ N(0, 1)?

Run from the repo root:  .venv/bin/python experiments/run_experiment_a.py
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
warnings.filterwarnings("ignore", category=np.exceptions.ComplexWarning)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from beyond_pairs.cointegration import (  # noqa: E402
    adf_pvalue,
    johansen,
    normalise_on_rows,
    pairwise_engle_granger,
    subspace_angles_deg,
)
from beyond_pairs.forecasting import fit_var1, forecast_cov, forecast_mean, half_lives  # noqa: E402
from beyond_pairs.simulation import ASSETS, SPREADS, TRUE_B, simulate_market, train_test_split  # noqa: E402

N_TRAIN = 1000
HORIZONS = [1, 5, 10]
OUT = ROOT / "results"


def fmt(a: np.ndarray, d: int = 3) -> str:
    return np.array2string(np.asarray(a), precision=d, suppress_small=True)


def main() -> dict:
    OUT.mkdir(exist_ok=True)
    market = simulate_market()
    prices = market.prices
    p_train, p_test = train_test_split(prices, N_TRAIN)
    summary: dict = {}

    # 2. Pairs ---------------------------------------------------------------
    eg = pairwise_engle_granger(p_train)
    summary["pairs_engle_granger_p"] = dict(zip(eg["pair"], eg["p_value"].round(3)))
    print("\n[2] Engle-Granger p-values, every pair (train). Small (< 0.05) = cointegrated:")
    print(eg.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # 3. Johansen ------------------------------------------------------------
    jo = johansen(p_train)
    print(f"\n[3] Johansen on train (lagged differences chosen by BIC: {jo.k_ar_diff})")
    tbl = pd.DataFrame(
        {
            "H0: rank <=": range(len(ASSETS)),
            "trace": jo.trace_stats,
            "crit 95%": jo.trace_crit95,
            "max-eig": jo.maxeig_stats,
            "crit 95% ": jo.maxeig_crit95,
        }
    )
    print(tbl.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"    rank (trace) = {jo.rank_trace}, rank (max-eig) = {jo.rank_maxeig}, truth = 2")

    r = 2  # use the true rank for the comparison; flagged if the test disagrees
    beta_hat = normalise_on_rows(jo.beta(r), [2, 3])
    angles = subspace_angles_deg(beta_hat, TRUE_B)
    print("\n    Estimated vectors (normalised so C, D rows = identity) vs truth:")
    comp = pd.DataFrame(
        {
            "b1 est": beta_hat[:, 0],
            "b1 true": TRUE_B[:, 0],
            "b2 est": beta_hat[:, 1],
            "b2 true": TRUE_B[:, 1],
        },
        index=ASSETS,
    )
    print(comp.to_string(float_format=lambda x: f"{x:+.3f}"))
    print(f"    principal angles to the true space: {fmt(angles, 2)} degrees")

    # Trend leakage: how much of the random walks X, Y sneaks into each
    # estimated spread. With A = X, B = Y, C = X + Y + Z, D = 2X - Y + V:
    #   loading on X = b_A + b_C + 2 b_D,   loading on Y = b_B + b_C - b_D.
    # The true vectors give exactly 0; any non-zero value is a tiny random walk
    # hiding inside the "stationary" spread.
    L = np.array([[1, 0], [0, 1], [1, 1], [2, -1]])  # rows A..D, cols X, Y
    leak = beta_hat.T @ L  # rows = spreads, cols = (X, Y)
    print("    trend leakage (loading of each estimated spread on X and on Y; truth 0):")
    for s, (lx, ly) in zip(SPREADS, leak):
        print(f"      {s}_hat: X {lx:+.4f}   Y {ly:+.4f}")
    summary["trend_leakage_XY"] = leak.round(5).tolist()
    summary.update(
        lag_k_ar_diff=jo.k_ar_diff,
        rank_trace=jo.rank_trace,
        rank_maxeig=jo.rank_maxeig,
        beta_hat=beta_hat.round(4).tolist(),
        angles_deg=angles.round(3).tolist(),
    )

    # 4. Estimated spreads ---------------------------------------------------
    U_hat = pd.DataFrame(prices.values @ beta_hat, columns=[f"{s}_hat" for s in SPREADS])
    U_train, U_test = train_test_split(U_hat, N_TRAIN)
    adf = {
        col: {"train": adf_pvalue(U_train[col]), "test": adf_pvalue(U_test[col])}
        for col in U_hat.columns
    }
    print("\n[4] ADF p-values of estimated spreads (small = stationary):")
    for col, d in adf.items():
        print(f"    {col}: train {d['train']:.4f}   test {d['test']:.4f}")
    summary["adf_p"] = {k: {kk: round(vv, 5) for kk, vv in v.items()} for k, v in adf.items()}

    # 5. VAR(1) --------------------------------------------------------------
    fit = fit_var1(U_train.values)
    F_true, S_true = market.params.F, market.params.Sigma_eps
    print("\n[5] VAR(1) on train spreads")
    print("    F estimated:\n" + fmt(fit.F) + "\n    F true:\n" + fmt(F_true))
    print("    Sigma estimated:\n" + fmt(fit.Sigma) + "\n    Sigma true:\n" + fmt(S_true))
    print(f"    mu estimated: {fmt(fit.mu)}  (truth 0, up to the constant Johansen absorbs)")
    print(f"    half-lives (days) est {fmt(half_lives(fit.F), 2)} vs true {fmt(half_lives(F_true), 2)}")
    print(f"    stable: {fit.is_stable}")
    summary.update(
        F_hat=fit.F.round(4).tolist(),
        Sigma_hat=fit.Sigma.round(4).tolist(),
        mu_hat=fit.mu.round(4).tolist(),
        half_lives_hat=half_lives(fit.F).round(3).tolist(),
        half_lives_true=half_lives(F_true).round(3).tolist(),
    )

    # 6. Out-of-sample forecast calibration ----------------------------------
    # Decision at day t uses only U_t and train-fitted parameters.
    print("\n[6] Out-of-sample check on test: z = (U_{t+T} - m_T) / sd_T should be ~N(0,1)")
    print("    (ideal: mean 0, sd 1, 95% coverage 0.95)")
    U = U_hat.values
    calib = {}
    for T in HORIZONS:
        sd = np.sqrt(np.diag(forecast_cov(fit.F, fit.Sigma, T)))
        z = np.array(
            [(U[t + T] - forecast_mean(fit, U[t], T)) / sd for t in range(N_TRAIN, len(U) - T)]
        )
        for i, s in enumerate(SPREADS):
            zi = z[:, i]
            row = {
                "mean": float(zi.mean()),
                "sd": float(zi.std(ddof=1)),
                "cover95": float(np.mean(np.abs(zi) < 1.96)),
                "n": len(zi),
            }
            calib[f"T={T} {s}"] = row
            print(
                f"    T={T:>2} {s}_hat: mean {row['mean']:+.3f}  sd {row['sd']:.3f}  "
                f"95% coverage {row['cover95']:.3f}  (n={row['n']})"
            )
    print("    note: overlapping windows for T > 1, so these numbers are noisier than n suggests")
    summary["calibration"] = calib

    # Where does any out-of-sample bias come from? The leaked trend moves
    # between train and test, shifting the spread's level away from mu_hat.
    dX = market.trends.iloc[N_TRAIN:].mean() - market.trends.iloc[:N_TRAIN].mean()
    shift = leak @ dX.values
    print(
        f"    test-minus-train mean of X, Y: {fmt(dX.values, 2)}  ->  "
        f"level shift caused by leakage: {fmt(shift, 3)} (Z_hat, V_hat)"
    )
    summary["leakage_level_shift"] = shift.round(4).tolist()

    # Plot -------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
    for a in ASSETS:
        axes[0].plot(prices[a], label=a, lw=1)
    axes[0].set_title("Prices: four non-stationary assets")
    axes[0].legend(ncol=4)
    for i, (s, ax) in enumerate(zip(SPREADS, axes[1:])):
        true_dm = market.spreads[s] - market.spreads[s].iloc[:N_TRAIN].mean()
        est_dm = U_hat.iloc[:, i] - U_hat.iloc[:N_TRAIN, i].mean()
        ax.plot(true_dm, lw=1, label=f"true {s}")
        ax.plot(est_dm, lw=1, ls="--", label=f"estimated {s} (prices only)")
        ax.set_title(f"Spread {i + 1}: {['C - A - B', 'D - 2A + B'][i]} (demeaned on train)")
        ax.legend()
    for ax in axes:
        ax.axvline(N_TRAIN, color="k", lw=0.8, ls=":")
    axes[-1].set_xlabel("day (dotted line = train/test split)")
    fig.tight_layout()
    fig.savefig(OUT / "experiment_a.png", dpi=130)

    (OUT / "experiment_a_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {OUT / 'experiment_a.png'} and experiment_a_summary.json")
    return summary


if __name__ == "__main__":
    main()
