"""Results 3 and 4: marginal asset inclusion.

Part 1 - the marginal inclusion map (Result 3).
  For every expected-fall vector a on a grid, find the globally best basket (with
  the 'leave asset j out' corners as exact candidates) and colour the point by which
  assets it holds. Corners are confirmed with the one-sided derivative test.
  (a) homogeneous market, true parameters, c = 0.02   (b) same, c = 0.06
  (c) 'very slow' market, estimated (seed 42, day 1000), rho = 0   (d) same, rho = 1
  Also: share of days (stationary distribution of a) on which the best basket
  leaves an asset out, and a four-piece derivative decomposition on a real day.

Part 2 - does an optional asset help? (Result 4)
  Same markets as Experiment B. Each strategy trades every test day, either with all
  four assets or with asset j forbidden (j = A, B, C, D). Arms: oracle, walk-forward
  rho = 0 and rho = 2. Seed-level paired differences full - restricted.
  Result 4 says: the oracle's TRUE probability of profit can only rise, so its
  realised win rate should not fall. The estimated model's score also always rises
  (ex ante), but realised outcomes can fall.

Run:  .venv/bin/python experiments/run_inclusion.py [n_seeds]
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
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.linalg import solve_discrete_lyapunov  # noqa: E402

from beyond_pairs.cointegration import estimate_B  # noqa: E402
from beyond_pairs.engine import run_engine  # noqa: E402
from beyond_pairs.forecasting import fit_var1, forecast_cov, forecast_mean  # noqa: E402
from beyond_pairs.inclusion import inclusion_test, support_map  # noqa: E402
from beyond_pairs.simulation import ASSETS, TRUE_B, MarketParams, simulate_market  # noqa: E402
from beyond_pairs.uncertainty import bootstrap_ensemble  # noqa: E402

T = 10
C = 0.02
RHOS = (0.0, 2.0)
EXCLUDE = (None, 0, 1, 2, 3)
SCENARIOS = {
    "homogeneous": np.array([[0.90, 0.05], [0.02, 0.85]]),
    "slow": np.array([[0.98, 0.05], [0.02, 0.80]]),
    "very slow": np.array([[0.99, 0.03], [0.01, 0.80]]),
}
OUT = ROOT / "results"
LABELS = ["no trade (best P < 50%)", "all 4 assets"] + [f"leave {x} out" for x in ASSETS]
COLOURS = ["#d9d9d9", "#ffffff", "#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]


def params(F, seed):
    return MarketParams(seed=seed, F=F, x0=300.0, y0=200.0)


def a_cov(F, Sigma):
    """Covariance of a = (I - F^T)(U - mu) when U is in its stationary distribution."""
    G = solve_discrete_lyapunov(F, Sigma)
    A = np.eye(2) - np.linalg.matrix_power(F, T)
    return A @ G @ A.T


# --------------------------------------------------------------------------- part 1
def one_map(ax, title, V, B, cov_a, c, M=None, rho=0.0, n=161):
    sd = np.sqrt(np.diag(cov_a))
    g = np.linspace(-2.5, 2.5, n)
    X, Y = np.meshgrid(g, g)
    A_pts = np.column_stack([X.ravel() * sd[0], Y.ravel() * sd[1]])
    zbest, excl = support_map(A_pts, V, B, c, M, rho)
    cat = np.where(zbest < 0, 0, excl + 2).reshape(X.shape)
    ax.pcolormesh(X, Y, cat, cmap=ListedColormap(COLOURS), vmin=-0.5, vmax=5.5, shading="auto")
    # Share of days on which the best basket leaves an asset out (stationary a).
    draws = np.random.default_rng(0).multivariate_normal(np.zeros(2), cov_a, 20000)
    zb, ex = support_map(draws, V, B, c, M, rho, n_angles=720)
    share = {"corner_all_days": float((ex >= 0).mean()),
             "corner_traded_days": float((ex[zb > 0] >= 0).mean()),
             "no_trade": float((zb < 0).mean())}
    ax.set_title(f"{title}\nbest basket leaves an asset out on {share['corner_all_days']:.0%} of days",
                 fontsize=9)
    ax.set_xlabel("expected fall of spread 1 (Z), in sd")
    ax.set_ylabel("expected fall of spread 2 (V), in sd")
    ax.set_aspect("equal")
    return share


def part1(axes, ax_bar):
    shares = {}
    F = SCENARIOS["homogeneous"]
    p = params(F, 0)
    V = forecast_cov(F, p.Sigma_eps, T)
    cov = a_cov(F, p.Sigma_eps)
    shares["(a) homogeneous, truth, c=0.02"] = one_map(axes[0], "(a) homogeneous, true parameters, c = 0.02", V, TRUE_B, cov, 0.02)
    shares["(b) homogeneous, truth, c=0.06"] = one_map(axes[1], "(b) same market, costs x3 (c = 0.06)", V, TRUE_B, cov, 0.06)

    P = simulate_market(params(SCENARIOS["very slow"], 42)).prices.values
    B = estimate_B(P[:1000])
    fit = fit_var1((P @ B)[:1000])
    V = forecast_cov(fit.F, fit.Sigma, T)
    cov = a_cov(fit.F, fit.Sigma)
    ens = bootstrap_ensemble(P[:1000], B, T, 200, np.random.default_rng(0))
    M = ens.M(P[1000])
    shares["(c) very slow, estimated, rho=0"] = one_map(axes[2], "(c) 'very slow', estimated, rho = 0", V, B, cov, C)
    shares["(d) very slow, estimated, rho=1"] = one_map(axes[3], "(d) same, robust rho = 1", V, B, cov, C, M, 1.0)
    axes[0].legend(handles=[Patch(fc=col, ec="k", lw=0.5, label=l) for col, l in zip(COLOURS, LABELS)],
                   fontsize=7, loc="lower left")

    # Four-piece decomposition on a real day: Experiment A market, seed 42, day 1000.
    P = simulate_market().prices.values
    B = estimate_B(P[:1000])
    U = P @ B
    fit = fit_var1(U[:1000])
    V = forecast_cov(fit.F, fit.Sigma, T)
    a = U[1000] - forecast_mean(fit, U[1000], T)
    M = bootstrap_ensemble(P[:1000], B, T, 100, np.random.default_rng(0)).M(P[1000])
    rows = []
    for j in range(4):
        for rho in (0.0, 1.0):
            r = inclusion_test(a, V, B, j, C, M, rho)
            for side in ("long", "short"):
                rows.append({"asset": ASSETS[j], "rho": rho, "side": side, "z_without": r["z0"],
                             **{k: r[side][k] for k in ("profit", "cost", "uncertainty", "risk", "total")}})
    dec = pd.DataFrame(rows)
    show = dec[(dec.asset == "A") & (dec.rho == 1.0)]
    keys = ["profit", "cost", "uncertainty", "risk", "total"]
    x = np.arange(len(keys))
    for k, (_, r) in enumerate(show.iterrows()):
        ax_bar.bar(x + (k - 0.5) * 0.38, [r[q] for q in keys], 0.38, label=f"add A {r.side}")
    ax_bar.axhline(0, color="k", lw=0.8)
    ax_bar.set_xticks(x, ["incremental\nprofit", "incremental\ncost", "estimation\nuncertainty",
                          "covariance\nrisk", "TOTAL\ndZ_R/du"], fontsize=8)
    ax_bar.set_ylabel("one-sided derivative of Z_R (per unit of A)")
    ax_bar.set_title("(e) Result 3 on a real day (Exp. A market, day 1000, rho = 1):\n"
                     "adding A either way lowers Z_R, so the best basket leaves A out", fontsize=9)
    ax_bar.legend(fontsize=8)
    return shares, dec


# --------------------------------------------------------------------------- part 2
def seed_summary(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["arm", "excl"])
    out = g.agg(n=("win", "size"), z=("z", "mean"), win=("win", "mean"),
                ret=("ret_bp", "mean"), sd=("ret_bp", "std"),
                local_add=("incl_gain", lambda x: (x > 0).mean())).reset_index()
    out["sharpe"] = out.ret / out.sd
    # Local (Result 3) vs global: does the full optimum beat the restricted one?
    full = df[df.excl == -1].set_index(["arm", "t"]).z
    r = df[df.excl >= 0].join(full.rename("z_full"), on=["arm", "t"])
    loc, glo = r.incl_gain > 0, r.z_full > r.z + 1e-9
    agree = r.assign(both=loc & glo, glob_only=~loc & glo, loc_only=loc & ~glo, neither=~loc & ~glo)
    agree = agree.groupby(["arm", "excl"])[["both", "glob_only", "loc_only", "neither"]].sum().reset_index()
    return out.merge(agree, on=["arm", "excl"], how="left")


def study(n_seeds: int) -> pd.DataFrame:
    frames, t0 = [], time.time()
    for name, F in SCENARIOS.items():
        p0 = params(F, 0)
        for s in range(1, n_seeds + 1):
            P = simulate_market(params(F, s)).prices.values
            orc = run_engine(P, T=T, c=C, oracle=(TRUE_B, F, p0.Sigma_eps), exclude=EXCLUDE, kinks=True)
            orc["arm"] = "oracle"
            wf = run_engine(P, T=T, c=C, rhos=RHOS, seed=s, exclude=EXCLUDE, kinks=True)
            wf["arm"] = "rho=" + wf["rho"].map(lambda r: f"{r:g}")
            ss = seed_summary(pd.concat([orc, wf], ignore_index=True))
            ss["scenario"], ss["seed"] = name, s
            frames.append(ss)
        print(f"  {name}: {n_seeds} seeds done ({time.time() - t0:.0f}s)", flush=True)
    return pd.concat(frames, ignore_index=True)


def paired(seeds: pd.DataFrame) -> pd.DataFrame:
    """Full universe minus asset-j-forbidden universe, paired by seed."""
    rows = []
    for (name, arm), d in seeds.groupby(["scenario", "arm"], sort=False):
        full = d[d.excl == -1].set_index("seed")
        for j in range(4):
            rst = d[d.excl == j].set_index("seed")
            row = {"scenario": name, "arm": arm, "optional_asset": ASSETS[j]}
            for m in ("z", "win", "ret", "sharpe"):
                diff = full[m] - rst[m]
                row[f"d_{m}"] = diff.mean()
                row[f"t_{m}"] = diff.mean() / (diff.std(ddof=1) / np.sqrt(len(diff)))
                row[f"{m}_without"] = rst[m].mean()
                row[f"{m}_full"] = full[m].mean()
            row["seeds_full_better_sharpe"] = float((full.sharpe > rst.sharpe).mean())
            row["seeds_full_better_win"] = float((full.win > rst.win).mean())
            tot = rst[["both", "glob_only", "loc_only", "neither"]].sum()
            row["local_add_share"] = (tot.both + tot.loc_only) / tot.sum()
            row["global_add_share"] = (tot.both + tot.glob_only) / tot.sum()
            row["local_global_agree"] = (tot.both + tot.neither) / tot.sum()
            row["local_add_but_global_not"] = tot.loc_only / tot.sum()
            rows.append(row)
    return pd.DataFrame(rows)


def plot_result4(res: pd.DataFrame, axes) -> None:
    sub = res[res.optional_asset == "C"]
    arms = ["oracle", "rho=0", "rho=2"]
    x = np.arange(len(SCENARIOS))
    for k, arm in enumerate(arms):
        r = sub[sub.arm == arm].set_index("scenario").loc[list(SCENARIOS)]
        axes[0].bar(x + (k - 1) * 0.27, 100 * r.d_win, 0.27, label=arm)
        axes[1].bar(x + (k - 1) * 0.27, r.d_sharpe, 0.27, label=arm)
    for ax, lab in zip(axes, ["win rate: with C minus without C (pp)", "per-trade Sharpe: with C minus without C"]):
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(x, list(SCENARIOS))
        ax.set_ylabel(lab, fontsize=8)
        ax.legend(fontsize=8)
    axes[0].set_title("(f) Result 4: does optional asset C help?\nwin rate (the quantity the score targets)", fontsize=9)
    axes[1].set_title("(g) ... and risk-adjusted return", fontsize=9)


def main(n_seeds: int) -> None:
    OUT.mkdir(exist_ok=True)
    fig = plt.figure(figsize=(18, 10))
    gs = fig.add_gridspec(2, 4)
    map_axes = [fig.add_subplot(gs[0, k]) for k in range(4)]
    ax_bar = fig.add_subplot(gs[1, 0:2])
    r4_axes = [fig.add_subplot(gs[1, 2]), fig.add_subplot(gs[1, 3])]

    print("Part 1 - marginal inclusion map")
    shares, dec = part1(map_axes, ax_bar)
    for k, v in shares.items():
        print(f"  {k:<36} leave-one-out optimum on {v['corner_all_days']:.1%} of days "
              f"({v['corner_traded_days']:.1%} of days with best P > 50%); no-trade {v['no_trade']:.1%}")
    print("\n  Derivative decomposition (Exp. A market, seed 42, day 1000):")
    print(dec.to_string(index=False, float_format=lambda x: f"{x:+.3f}"))
    dec.to_csv(OUT / "inclusion_decomposition.csv", index=False)
    pd.DataFrame(shares).T.to_csv(OUT / "inclusion_map_shares.csv")

    print(f"\nPart 2 - optional asset study, {n_seeds} seeds per scenario")
    seeds = study(n_seeds)
    seeds.to_csv(OUT / "inclusion_seeds.csv", index=False)
    res = paired(seeds)
    res.to_csv(OUT / "inclusion_summary.csv", index=False)
    plot_result4(res, r4_axes)
    fig.tight_layout()
    fig.savefig(OUT / "inclusion.png", dpi=120)

    pd.set_option("display.width", 250)
    cols = ["scenario", "arm", "optional_asset", "d_z", "win_without", "win_full", "d_win", "t_win",
            "sharpe_without", "sharpe_full", "d_sharpe", "t_sharpe", "seeds_full_better_sharpe",
            "local_add_share", "global_add_share", "local_global_agree", "local_add_but_global_not"]
    print("\n" + res[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nSaved results/inclusion.png, inclusion_summary.csv, inclusion_seeds.csv, inclusion_decomposition.csv")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
