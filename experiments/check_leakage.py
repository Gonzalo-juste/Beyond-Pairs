"""Is 'trend leakage' really what miscalibrates the forecasts? Many-seed check.

Three arms, all scored on the same test days with z = (U_{t+T} - m_T) / sd_T:

  oracle_B   true B (no leakage possible), VAR fitted on train
  fixed_B    B estimated by Johansen on train, VAR fitted on train (Experiment A)
  walk_fwd   B and VAR re-estimated every REFIT days on an expanding window

Exact prediction of the leakage part of the forecast error (fixed_B arm).
Write the estimated spread as  U_hat_t = U_t + g_t,  where g_t = leak^T (X_t, Y_t)
is the slice of trend that the weight error lets through. The forecast is
m_t = mu_hat + F_hat^T (U_hat_t - mu_hat), so the part of the error that comes
from g is

    p_t = (g_{t+T} - F_hat^T g_t) - (I - F_hat^T) g_bar_train

(the leaked trend's move, minus what the model "learnt" about it in train).
If leakage explains the bias, then mean(p_t)/sd_T should match the observed z-mean,
seed by seed, with slope ~1.

Run:  .venv/bin/python experiments/check_leakage.py [n_seeds]
"""

from __future__ import annotations

import json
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

from beyond_pairs.cointegration import johansen, normalise_on_rows  # noqa: E402
from beyond_pairs.forecasting import fit_var1, forecast_cov, forecast_mean  # noqa: E402
from beyond_pairs.simulation import SPREADS, TRUE_B, MarketParams, simulate_market  # noqa: E402

N_TRAIN = 1000
T = 10
REFIT = 50
L = np.array([[1, 0], [0, 1], [1, 1], [2, -1]])  # loadings of A..D on (X, Y)
OUT = ROOT / "results"


def estimate_B(prices: np.ndarray) -> np.ndarray:
    jo = johansen(pd.DataFrame(prices), k_ar_diff=0)  # lag fixed: BIC picked 0 in Experiment A
    return normalise_on_rows(jo.beta(2), [2, 3])


def z_scores(U: np.ndarray, fit, start: int, stop: int) -> np.ndarray:
    sd = np.sqrt(np.diag(forecast_cov(fit.F, fit.Sigma, T)))
    return np.array([(U[t + T] - forecast_mean(fit, U[t], T)) / sd for t in range(start, stop)])


def stats(z: np.ndarray) -> dict:
    return {
        f"{s}_{k}": v
        for i, s in enumerate(SPREADS)
        for k, v in {
            "mean": z[:, i].mean(),
            "sd": z[:, i].std(ddof=1),
            "cover": np.mean(np.abs(z[:, i]) < 1.96),
        }.items()
    }


def run_seed(seed: int) -> dict:
    m = simulate_market(MarketParams(seed=seed))
    P = m.prices.values
    XY = m.trends.values
    n = len(P)
    last = n - T  # last decision day (exclusive)
    row: dict = {"seed": seed}

    # Arm 1: oracle B ------------------------------------------------------
    U = P @ TRUE_B
    fit = fit_var1(U[:N_TRAIN])
    row.update({f"oracle_{k}": v for k, v in stats(z_scores(U, fit, N_TRAIN, last)).items()})

    # Arm 2: fixed estimated B --------------------------------------------
    B_hat = estimate_B(P[:N_TRAIN])
    U_hat = P @ B_hat
    fit = fit_var1(U_hat[:N_TRAIN])
    z = z_scores(U_hat, fit, N_TRAIN, last)
    row.update({f"fixed_{k}": v for k, v in stats(z).items()})

    leak = B_hat.T @ L  # 2 x 2: rows spreads, cols (X, Y)
    g = XY @ leak.T  # n x 2, leaked trend inside each spread
    FT = np.linalg.matrix_power(fit.F, T)
    g_bar = g[:N_TRAIN].mean(axis=0)
    p = np.array([(g[t + T] - FT @ g[t]) - (np.eye(2) - FT) @ g_bar for t in range(N_TRAIN, last)])
    sd = np.sqrt(np.diag(forecast_cov(fit.F, fit.Sigma, T)))
    for i, s in enumerate(SPREADS):
        row[f"pred_{s}_mean"] = p[:, i].mean() / sd[i]
        row[f"leak_{s}_X"], row[f"leak_{s}_Y"] = leak[i]

    # Arm 3: walk-forward --------------------------------------------------
    zs = []
    for start in range(N_TRAIN, last, REFIT):
        stop = min(start + REFIT, last)
        B_w = estimate_B(P[:start])
        U_w = P @ B_w
        fit_w = fit_var1(U_w[:start])
        zs.append(z_scores(U_w, fit_w, start, stop))
    row.update({f"walk_{k}": v for k, v in stats(np.vstack(zs)).items()})
    return row


def main(n_seeds: int) -> None:
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    df = pd.DataFrame([run_seed(s) for s in range(1, n_seeds + 1)])
    df.to_csv(OUT / "leakage_check_seeds.csv", index=False)
    print(f"{n_seeds} seeds, T = {T}, walk-forward refit every {REFIT} days  ({time.time() - t0:.0f}s)\n")

    arms = {"oracle_B": "oracle", "fixed_B": "fixed", "walk_fwd": "walk"}
    print("Per-seed z-mean should be ~0, per-seed z-sd ~1, coverage ~0.95.")
    print("'spread of z-mean' = how far off a single run's calibration typically is.\n")
    summary = {}
    for s in SPREADS:
        print(f"Spread {s}:")
        print(f"  {'arm':<9} {'avg z-mean':>10} {'spread of z-mean':>17} {'RMS z-mean':>11} {'avg z-sd':>9} {'avg cover':>10} {'worst cover':>12}")
        for name, k in arms.items():
            zm = df[f"{k}_{s}_mean"]
            r = {
                "avg_zmean": zm.mean(),
                "sd_zmean": zm.std(ddof=1),
                "rms_zmean": np.sqrt((zm**2).mean()),
                "avg_zsd": df[f"{k}_{s}_sd"].mean(),
                "avg_cover": df[f"{k}_{s}_cover"].mean(),
                "worst_cover": df[f"{k}_{s}_cover"].min(),
            }
            summary[f"{name}_{s}"] = r
            print(
                f"  {name:<9} {r['avg_zmean']:>+10.3f} {r['sd_zmean']:>17.3f} {r['rms_zmean']:>11.3f} "
                f"{r['avg_zsd']:>9.3f} {r['avg_cover']:>10.3f} {r['worst_cover']:>12.3f}"
            )
        print()

    # Does the exact leakage formula explain the fixed-B bias, seed by seed?
    print("Leakage formula vs observed (fixed_B arm), across seeds:")
    for s in SPREADS:
        x = df[f"pred_{s}_mean"].values
        y = df[f"fixed_{s}_mean"].values
        o = df[f"oracle_{s}_mean"].values
        slope, intercept = np.polyfit(x, y, 1)
        corr = np.corrcoef(x, y)[0, 1]
        # If leakage is the whole story, fixed - predicted should look like the oracle arm.
        resid = y - x
        print(
            f"  {s}: slope {slope:.2f}, intercept {intercept:+.3f}, corr {corr:.2f}, R^2 {corr**2:.2f}; "
            f"sd(observed - predicted) {resid.std(ddof=1):.3f} vs sd(oracle z-mean) {o.std(ddof=1):.3f}"
        )
        summary[f"formula_{s}"] = {"slope": slope, "intercept": intercept, "r2": corr**2}
    abs_leak = df[["leak_Z_X", "leak_Z_Y", "leak_V_X", "leak_V_Y"]].abs()
    print(f"\nTypical |leak| loading: median {np.median(abs_leak.values):.4f}, 90th pct {np.quantile(abs_leak.values, 0.9):.4f}")

    (OUT / "leakage_check_summary.json").write_text(json.dumps(summary, indent=2, default=float))

    # Plots ----------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    bins = np.linspace(-1.5, 1.5, 41)
    for name, k in arms.items():
        axes[0].hist(df[f"{k}_V_mean"], bins=bins, alpha=0.5, label=name)
    axes[0].axvline(0, color="k", lw=0.8)
    axes[0].set_title(f"V: per-seed z-mean at T={T} (ideal: tight around 0)")
    axes[0].legend()
    for name, k in arms.items():
        axes[1].hist(df[f"{k}_V_cover"], bins=np.linspace(0.5, 1, 26), alpha=0.5, label=name)
    axes[1].axvline(0.95, color="k", lw=0.8)
    axes[1].set_title("V: per-seed 95% interval coverage (ideal 0.95)")
    axes[1].legend()
    for s, c in zip(SPREADS, ["C0", "C1"]):
        axes[2].scatter(df[f"pred_{s}_mean"], df[f"fixed_{s}_mean"], s=10, alpha=0.6, color=c, label=s)
    lim = [-1.5, 1.5]
    axes[2].plot(lim, lim, "k--", lw=0.8, label="y = x")
    axes[2].set_xlim(lim)
    axes[2].set_ylim(lim)
    axes[2].set_xlabel("predicted z-mean from leakage formula")
    axes[2].set_ylabel("observed z-mean (fixed_B)")
    axes[2].set_title("Does the leakage formula explain the bias?")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(OUT / "leakage_check.png", dpi=130)
    print(f"\nSaved results/leakage_check.png, leakage_check_seeds.csv, leakage_check_summary.json")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
