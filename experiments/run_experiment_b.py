"""Experiment B: when does robustness change WHICH basket we trade, and does it help?

Result 1 says: if M = cV, robustness cannot change the ranking of baskets.
So we build markets where M is NOT proportional to V, by making one spread
slow (hard to estimate) and the other fast (easy):

  homogeneous : half-lives ~ 7.8 / 3.8 days  (Experiment A market)
  slow        : half-lives ~ 47  / 3.0 days
  very slow   : half-lives ~ 82  / 3.1 days

Part 1 (Result 2 picture): on one day, the two pure baskets
  basket 1 = spread 1 only (assets A, B, C),  basket 2 = spread 2 only (A, B, D)
have robust scores Z_R = Z - rho u that cross at rho* = (Z_1 - Z_2)/(u_1 - u_2),
and the best basket over all directions rotates as rho grows.

Part 2 (selection study): trade the best basket EVERY test day (no threshold,
so only the choice of basket differs between arms), T = 10, P&L in basis points
of gross notional. Arms: oracle (true parameters), walk-forward rho = 0, 0.5, 1, 2.
Significance: seed-level paired differences vs rho = 0 (seeds are independent).

Prices start at X0 = 300, Y0 = 200 so that they stay positive (needed for returns).

Run:  .venv/bin/python experiments/run_experiment_b.py [n_seeds]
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
from beyond_pairs.engine import run_engine  # noqa: E402
from beyond_pairs.forecasting import fit_var1, forecast_cov, forecast_mean, half_lives  # noqa: E402
from beyond_pairs.probability import (  # noqa: E402
    best_direction,
    direction_grid,
    prob_profit,
    scores,
    switching_threshold,
    uncertainty_ratio,
)
from beyond_pairs.simulation import TRUE_B, MarketParams, simulate_market  # noqa: E402
from beyond_pairs.uncertainty import bootstrap_ensemble  # noqa: E402

T = 10
C = 0.02
RHOS = (0.0, 0.5, 1.0, 2.0)
SCENARIOS = {
    "homogeneous": np.array([[0.90, 0.05], [0.02, 0.85]]),
    "slow": np.array([[0.98, 0.05], [0.02, 0.80]]),
    "very slow": np.array([[0.99, 0.03], [0.01, 0.80]]),
}
OUT = ROOT / "results"


def params(F: np.ndarray, seed: int) -> MarketParams:
    return MarketParams(seed=seed, F=F, x0=300.0, y0=200.0)


def angle_deg(h: np.ndarray) -> float:
    return float(np.degrees(np.arctan2(h[1], h[0])) % 360)


# --------------------------------------------------------------------------- part 1
def rho_star_demo(ax_lines, ax_angle) -> dict:
    P = simulate_market(params(SCENARIOS["very slow"], 42)).prices.values
    B = estimate_B(P[:1000])
    U = P @ B
    fit = fit_var1(U[:1000])
    V = forecast_cov(fit.F, fit.Sigma, T)
    ens = bootstrap_ensemble(P[:1000], B, T, 200, np.random.default_rng(0))

    # First test day where basket 1 looks better nominally but is less certain.
    for t in range(1000, 1300):
        a = U[t] - forecast_mean(fit, U[t], T)
        M = ens.M(P[t])
        h1 = np.array([np.sign(a[0]) or 1.0, 0.0])
        h2 = np.array([0.0, np.sign(a[1]) or 1.0])
        z1, z2 = scores(np.vstack([h1, h2]), a, V, B, C)
        u1, u2 = uncertainty_ratio(h1, M, V), uncertainty_ratio(h2, M, V)
        if z1 > z2 > 0 and u1 > u2:
            rs = switching_threshold(z1, z2, u1, u2)
            if 0.3 < rs < 2.5:
                break
    else:
        raise RuntimeError("no suitable demo day found")

    rho_axis = np.linspace(0, 3, 121)
    ax_lines.plot(rho_axis, z1 - rho_axis * u1, label=f"basket 1 (A, B, C): Z={z1:.2f}, u={u1:.2f}")
    ax_lines.plot(rho_axis, z2 - rho_axis * u2, label=f"basket 2 (A, B, D): Z={z2:.2f}, u={u2:.2f}")
    ax_lines.axvline(rs, color="k", ls=":", lw=1)
    ax_lines.annotate(f"rho* = {rs:.2f}", (rs, z1 - rs * u1), xytext=(8, 12), textcoords="offset points")
    ax_lines.set_xlabel("rho (size of uncertainty set)")
    ax_lines.set_ylabel("robust score Z_R = Z - rho u")
    ax_lines.set_title(f"(a) Ranking switch, day {t} ('very slow' market)")
    ax_lines.legend(fontsize=8)

    best = [best_direction(a, V, B, C, M, r) for r in rho_axis]
    ax_angle.plot(rho_axis, [angle_deg(h) for h, _ in best])
    ax_angle.axhline(angle_deg(h1), color="C0", ls="--", lw=0.8, label="pure basket 1")
    ax_angle.axhline(angle_deg(h2), color="C1", ls="--", lw=0.8, label="pure basket 2")
    ax_angle.set_xlabel("rho")
    ax_angle.set_ylabel("direction of best h (degrees)")
    ax_angle.set_title("(b) Best basket rotates toward the reliable spread")
    ax_angle.legend(fontsize=8)

    demo = {
        "day": t,
        "a": a.round(3).tolist(),
        "V": V.round(3).tolist(),
        "M": M.round(4).tolist(),
        "Z1": z1, "Z2": z2, "u1": u1, "u2": u2, "rho_star": rs,
        "best_angle_rho0": angle_deg(best[0][0]),
        "best_angle_rho3": angle_deg(best[-1][0]),
    }
    print(f"Part 1 - ranking switch (very slow market, seed 42, day {t}, T = {T})")
    print(f"  expected fall a = {demo['a']}")
    print(f"  basket 1: Z = {z1:.3f}, u = {u1:.3f}  -> P = {prob_profit(z1):.3f} at rho = 0")
    print(f"  basket 2: Z = {z2:.3f}, u = {u2:.3f}  -> P = {prob_profit(z2):.3f} at rho = 0")
    print(f"  rho* = ({z1:.3f} - {z2:.3f}) / ({u1:.3f} - {u2:.3f}) = {rs:.3f}")
    print(f"  best direction: {demo['best_angle_rho0']:.0f} deg at rho = 0 -> {demo['best_angle_rho3']:.0f} deg at rho = 3")
    print(f"  (pure basket 1 = {angle_deg(h1):.0f} deg, pure basket 2 = {angle_deg(h2):.0f} deg)\n")
    return demo


# --------------------------------------------------------------------------- part 2
def study(n_seeds: int) -> pd.DataFrame:
    frames = []
    t0 = time.time()
    for name, F in SCENARIOS.items():
        p0 = params(F, 0)
        for s in range(1, n_seeds + 1):
            P = simulate_market(params(F, s)).prices.values
            orc = run_engine(P, T=T, c=C, oracle=(TRUE_B, F, p0.Sigma_eps))
            orc["arm"] = "oracle"
            wf = run_engine(P, T=T, c=C, rhos=RHOS, seed=s)
            wf["arm"] = "rho=" + wf["rho"].map(lambda r: f"{r:g}")
            for f in (orc, wf):
                f["scenario"], f["seed"] = name, s
            frames += [orc, wf]
        print(f"  {name}: {n_seeds} seeds done ({time.time() - t0:.0f}s)", flush=True)
    return pd.concat(frames, ignore_index=True)


def analyse(df: pd.DataFrame, ax) -> pd.DataFrame:
    arms = ["oracle"] + [f"rho={r:g}" for r in RHOS]
    rows = []
    for name in SCENARIOS:
        d = df[df.scenario == name]
        seed_mean = d.groupby(["arm", "seed"]).ret_bp.mean().unstack("arm")
        base = d[d.arm == "rho=0"].set_index(["seed", "t"])
        for arm in arms:
            g = d[d.arm == arm]
            diff = seed_mean[arm] - seed_mean["rho=0"]
            row = {
                "scenario": name,
                "arm": arm,
                "mean_ret_bp": g.ret_bp.mean(),
                "se_bp": seed_mean[arm].std(ddof=1) / np.sqrt(len(seed_mean)),
                "per_trade_sharpe": g.ret_bp.mean() / g.ret_bp.std(ddof=1),
                "win": g.win.mean(),
                "calib_gap": g.p_pred.mean() - g.win.mean(),
                "diff_vs_rho0_bp": diff.mean(),
                "t_stat_vs_rho0": diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff))) if arm != "rho=0" else np.nan,
            }
            if arm.startswith("rho") and arm != "rho=0":
                cur = g.set_index(["seed", "t"])
                a0 = np.arctan2(base.h2, base.h1)
                a1 = np.arctan2(cur.h2, cur.h1)
                dang = np.degrees(np.abs(a1 - a0))
                row["median_rotation_deg"] = float(np.median(np.minimum(dang, 360 - dang)))
            rows.append(row)
    res = pd.DataFrame(rows)

    for i, name in enumerate(SCENARIOS):
        r = res[(res.scenario == name) & res.arm.str.startswith("rho")]
        ax.errorbar(np.array(RHOS) + 0.03 * (i - 1), r.mean_ret_bp, yerr=2 * r.se_bp, marker="o",
                    capsize=3, color=f"C{i}", label=name)
        o = res[(res.scenario == name) & (res.arm == "oracle")].mean_ret_bp.iloc[0]
        ax.axhline(o, color=f"C{i}", ls="--", lw=0.8)
    ax.set_xlabel("rho")
    ax.set_ylabel("mean return per trade (bp of gross notional)")
    ax.set_title("(c) Trade every day: does robust selection pay?\n(dashed = oracle; bars = 2 s.e. over seeds)")
    ax.legend(fontsize=8)
    return res


def main(n_seeds: int) -> None:
    OUT.mkdir(exist_ok=True)
    for name, F in SCENARIOS.items():
        print(f"{name:<12} true half-lives (days): {np.round(half_lives(F), 1)}")
    print()
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    demo = rho_star_demo(axes[0], axes[1])

    print(f"Part 2 - selection study, {n_seeds} seeds per scenario")
    df = study(n_seeds)
    df.to_csv(OUT / "experiment_b_decisions.csv.gz", index=False)
    res = analyse(df, axes[2])
    res.to_csv(OUT / "experiment_b_summary.csv", index=False)
    fig.tight_layout()
    fig.savefig(OUT / "experiment_b.png", dpi=130)

    pd.set_option("display.width", 200)
    cols = ["scenario", "arm", "mean_ret_bp", "se_bp", "diff_vs_rho0_bp", "t_stat_vs_rho0",
            "per_trade_sharpe", "win", "calib_gap", "median_rotation_deg"]
    print("\n" + res[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    pd.Series(demo).to_json(OUT / "experiment_b_rho_star_demo.json", indent=2)
    print("\nSaved results/experiment_b.png, experiment_b_summary.csv, decisions .csv.gz")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 150)
