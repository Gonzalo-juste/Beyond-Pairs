"""Track B answers to Gonzalo's section 11, items 1-6. Outputs in results/handoff/.

Run:  .venv/bin/python experiments/run_handoff.py item1|item2|item3|item3b|item45|item6|all
"""

from __future__ import annotations

import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
warnings.filterwarnings("ignore")

from beyond_pairs import handoff as H  # noqa: E402
from beyond_pairs.cointegration import estimate_B  # noqa: E402
from beyond_pairs.costs import round_trip_cost  # noqa: E402
from beyond_pairs.forecasting import forecast_cov  # noqa: E402
from beyond_pairs.inclusion import full_grid, inclusion_derivative  # noqa: E402
from beyond_pairs.simulation import TRUE_B, MarketParams, simulate_market  # noqa: E402
from beyond_pairs.uncertainty import bootstrap_ensemble  # noqa: E402

OUT = ROOT / "results" / "handoff"
OUT.mkdir(parents=True, exist_ok=True)
C_HALF = 0.02  # our half-spread; Gonzalo's round-trip c = 0.04
SCEN = {"homogeneous": np.array([[0.90, 0.05], [0.02, 0.85]]),
        "slow": np.array([[0.98, 0.05], [0.02, 0.80]]),
        "very slow": np.array([[0.99, 0.03], [0.01, 0.80]])}
DAYS = range(1000, 1250, 5)
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
F2 = lambda v: f"{v:.4f}"  # noqa: E731


def save(name, obj):
    with open(OUT / f"{name}.json", "w") as f:
        json.dump(obj, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))


# =============================================================================== item 1
def item1(n_seeds=300):
    exact = {}
    for k, g in H.GAMMA.items():
        N = H.exact_cointegration_space(g)
        exact[k] = {"dimension": N.shape[1], "D_weight_max": float(np.abs(N[3]).max()) if len(N) == 4 else None}
    with ProcessPoolExecutor(8) as ex:
        df = pd.DataFrame(list(ex.map(H.rank_gate_seed, range(1, n_seeds + 1))))
    df.to_csv(OUT / "item1_seeds.csv", index=False)
    s = {"exact": exact, "n_seeds": n_seeds}
    for c, truth in [("rank_base", 1), ("rank_i", 2), ("rank_ii", 1)]:
        s[c] = {"distribution": df[c].value_counts().sort_index().to_dict(), "share_correct": float((df[c] == truth).mean())}
    for case in ("i", "ii"):
        s[f"case_{case}"] = {"median_D_weight_strongest_vector": float(df[f"D_weight_vec1_{case}"].median()),
                             "median_angle_strongest_vector_to_b1_deg": float(df[f"angle_vec1_to_b1_{case}"].median()),
                             "share_2nd_direction_stationary_ADF_5pct": float((df[f"adf_p_vec2_{case}"] < 0.05).mean()),
                             "median_ADF_p_2nd_direction": float(df[f"adf_p_vec2_{case}"].median())}
    s["case_i"]["median_max_angle_to_true_space_deg"] = float(df.angle_space_i.median())
    save("item1", s)
    print(json.dumps(s, indent=2, default=str))


# =============================================================================== item 2
def item2():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(100_000, 2))
    ours = round_trip_cost(h @ H.EX_B.T, H.EX_C / 2)  # our function, half-spread = c/2
    his = H.cost_his(h)
    naive = H.cost_naive_spreads(h)
    hopt = np.array([1.0, 0.6944])
    # The gate under the WRONG (naive per-spread) cost
    th = {}
    for label, cost in [("asset-level (correct)", H.cost_his), ("naive per-spread (wrong)", H.cost_naive_spreads)]:
        reg = {rho: H.regime_numeric(rho, cost=cost) for rho in np.round(np.arange(0, 1.2001, 0.01), 2)}
        rs = sorted(reg)
        th[label] = {"long_until": max(r for r in rs if reg[r] == 1), "short_from": min(r for r in rs if reg[r] == -1),
                     "excluded_rhos": [r for r in rs if reg[r] == 0]}
    s = {"max_abs_diff_ours_vs_his_formula": float(np.abs(ours - his).max()),
         "naive_minus_true_min": float((naive - his).min()), "naive_over_true_median": float(np.median(naive / his)),
         "share_naive_strictly_higher": float(np.mean(naive > his + 1e-12)),
         "example_h_rho0_optimum": {"h": hopt.tolist(), "true_cost": float(H.cost_his(hopt)[0]), "naive_cost": float(H.cost_naive_spreads(hopt)[0])},
         "gate_under_each_cost_model_grid_0.01": th,
         "unit_mapping": "Gonzalo's c_j is a round-trip rate per unit; ours is a half-spread c with C = 2 sum c|w|; c_his = 2 c_ours. Our c = 0.02 equals his c_j = 0.04.",
         "code_audit": ["src/probability.py scores(): cost = round_trip_cost(H @ B.T, c), i.e. on w = Bh",
                        "src/inclusion.py: one-sided cost derivative on w = Bh, kink on the new asset",
                        "src/strategies.py and src/pilot.py accounting: costs charged on traded asset units (|dX| per asset)"]}
    save("item2", s)
    print(json.dumps(s, indent=2, default=str))


# =============================================================================== item 3
def item3():
    rows = []
    h0 = np.array([1.0, 0.0])
    for rho in [0, 0.3, 0.6, 0.7, 0.85, 1.0, 2.0]:
        f = H.gate_formulas(rho)
        hs, zs = H.global_opt(rho)
        eps = 1e-7
        dplus = (H.surplus_F(h0 + [0, eps], rho, f["z0"])[0] - H.surplus_F(h0, rho, f["z0"])[0]) / eps
        dminus = (H.surplus_F(h0 - [0, eps], rho, f["z0"])[0] - H.surplus_F(h0, rho, f["z0"])[0]) / eps
        ours = {s: inclusion_derivative(h0, np.array([0.0, sgn]), H.EX_A, H.EX_V, H.EX_B, H.EX_C / 2, H.EX_M, rho)["total"]
                for s, sgn in [("long", 1.0), ("short", -1.0)]}
        rows.append({"rho": rho, "z0_formula": f["z0"], "g_formula": f["g"], "q": f["q"],
                     "D+F_formula": f["g"] - f["q"], "D+F_finite_diff": dplus,
                     "D-F_formula": -f["g"] - f["q"], "D-F_finite_diff": dminus,
                     "our_Result3_long_x_S": ours["long"] * 2, "our_Result3_short_x_S": ours["short"] * 2,
                     "global_h2_over_h1": hs[1] / hs[0], "global_z_star": zs, "Phi_z0": float(__import__("scipy.stats").stats.norm.cdf(f["z0"])),
                     "Phi_z_star": float(__import__("scipy.stats").stats.norm.cdf(zs)),
                     "regime_global": H.regime_numeric(rho)})
    T1 = pd.DataFrame(rows)
    T1.to_csv(OUT / "item3_table.csv", index=False)
    lo = H.crossing_by_bisection(0.6, 0.7, "long")
    hi = H.crossing_by_bisection(0.7, 0.8, "short")
    exact_lo, exact_hi = (2.025 - 0.15) / 2.8875, (2.025 + 0.15) / 2.8875
    # global-optimiser scan around each boundary
    scan = {}
    for name, centre in [("long", exact_lo), ("short", exact_hi)]:
        scan[name] = {f"{d:+.0e}": H.regime_numeric(centre + d, tol=1e-14) for d in (-1e-3, -1e-4, 1e-4, 1e-3)}
    s = {"crossing_long_exact": exact_lo, "crossing_long_numeric": lo, "crossing_short_exact": exact_hi, "crossing_short_numeric": hi,
         "abs_error": [abs(lo - exact_lo), abs(hi - exact_hi)], "global_regime_just_below/above": scan,
         "his_table1": {"0.00": [0.6944, 0.9000, 1.2658], "0.30": [0.4246, 0.8250, 0.9389], "0.60": [0.0450, 0.7500, 0.7515],
                        "0.70": [0, 0.7250, 0.7250], "0.85": [-0.0464, 0.6875, 0.6910], "1.00": [-0.0781, 0.6500, 0.6664],
                        "2.00": [-0.1236, 0.4000, 0.5457]},
         "max_abs_diff_vs_his_table1": float(max(
             max(abs(r.global_h2_over_h1 - t[0]), abs(r.z0_formula - t[1]), abs(r.global_z_star - t[2]))
             for r, t in zip(T1.itertuples(), [[0.6944, 0.9, 1.2658], [0.4246, 0.825, 0.9389], [0.045, 0.75, 0.7515], [0, 0.725, 0.725],
                                                [-0.0464, 0.6875, 0.691], [-0.0781, 0.65, 0.6664], [-0.1236, 0.4, 0.5457]])))}
    save("item3", s)
    print(T1.to_string(index=False, float_format=F2))
    print(json.dumps(s, indent=2, default=str))


# --------------------------------------------------------------------------- item 3b: reconcile with C6
def _item3b_seed(args):
    from beyond_pairs import engine
    from beyond_pairs import probability

    scen, s, n_angles = args
    F = SCEN[scen]
    if n_angles != 360:
        engine.direction_grid = lambda n=n_angles: probability.direction_grid(n_angles)
    P = simulate_market(MarketParams(seed=s, F=F, x0=300.0, y0=200.0)).prices.values
    p0 = MarketParams(seed=0, F=F)
    out = []
    orc = engine.run_engine(P, T=10, c=C_HALF, oracle=(TRUE_B, F, p0.Sigma_eps), exclude=(None, 0, 1, 2, 3), kinks=True)
    orc["arm"] = "oracle"
    wf = engine.run_engine(P, T=10, c=C_HALF, rhos=(0.0, 2.0), seed=s, exclude=(None, 0, 1, 2, 3), kinks=True)
    wf["arm"] = "rho=" + wf["rho"].map(lambda r: f"{r:g}")
    df = pd.concat([orc, wf], ignore_index=True)
    full = df[df.excl == -1].set_index(["arm", "t"]).z
    r = df[df.excl >= 0].join(full.rename("z_full"), on=["arm", "t"])
    r = r.assign(scenario=scen, seed=s, n_angles=n_angles, local=r.incl_gain > 0, glob=r.z_full > r.z + 1e-9)
    out.append(r[["scenario", "seed", "n_angles", "arm", "t", "excl", "z", "z_full", "incl_gain", "local", "glob"]])
    return pd.concat(out)


def item3b(n_seeds=20):
    jobs = [(sc, s, na) for sc in ["homogeneous", "very slow"] for s in range(1, n_seeds + 1) for na in (360, 5760)]
    with ProcessPoolExecutor(8) as ex:
        d = pd.concat(list(ex.map(_item3b_seed, jobs)), ignore_index=True)
    d.to_csv(OUT / "item3b_days.csv.gz", index=False)
    d["z0_pos"] = d.z > 0
    d["kind"] = np.select([d.local & d.glob, ~d.local & ~d.glob, d.local & ~d.glob], ["agree", "agree", "local only"], "global only")
    t = d.groupby(["n_angles", "z0_pos", "kind"]).size().unstack(fill_value=0)
    t["share_agree"] = t.get("agree", 0) / t.sum(axis=1)
    print(t.to_string())
    by = d.groupby(["n_angles", "scenario", "arm"]).apply(lambda x: pd.Series({
        "agree_all_days": float((x.kind == "agree").mean()),
        "agree_when_z0_pos": float((x[x.z0_pos].kind == "agree").mean()),
        "days_z0_pos_share": float(x.z0_pos.mean()),
        "disagree_with_z0_pos": int((x[x.z0_pos].kind != "agree").sum()),
        "disagree_with_z0_nonpos": int((x[~x.z0_pos].kind != "agree").sum())})).reset_index()
    by.to_csv(OUT / "item3b_summary.csv", index=False)
    print(by.to_string(index=False, float_format=F2))
    # the remaining z0 > 0 disagreements: how big is the missed improvement?
    left = d[d.z0_pos & (d.kind != "agree")]
    save("item3b", {"by_grid": t.reset_index().to_dict("records"),
                    "z0_pos_disagreements": {str(k): int(v) for k, v in left.groupby(["n_angles", "kind"]).size().items()},
                    "median_abs_score_gap_of_those": float((left.z_full - left.z).abs().median()) if len(left) else 0.0})


# =============================================================================== items 4-5
def _ladder_seed(args):
    """Mechanisms a, b, c on one market: build M step by step, record the spectrum and
    whether robust selection changes the chosen basket."""
    scen, s = args
    F = SCEN[scen]
    m = simulate_market(MarketParams(seed=s, F=F, x0=300.0, y0=200.0, n_obs=1260))
    P, U = m.prices.values, m.spreads.values
    rng = np.random.default_rng([s, 7])
    grid_true = full_grid(TRUE_B, 720)[0]
    rows = []
    # a, b: B known, VAR only
    fit = H.var_ols(U[:1000])
    cs, Fs = H.var_bootstrap(U[:1000], fit, 500, rng)
    mu_hat = np.linalg.solve(np.eye(2) - fit["F"], fit["c"])
    V1, V10 = fit["Sigma"], forecast_cov(fit["F"], fit["Sigma"], 10)
    # c: B estimated, two-stage bootstrap (weights + VAR)
    Bh = estimate_B(P[:1000])
    Uh = P @ Bh
    fh = H.var_ols(Uh[:1000])
    muh = np.linalg.solve(np.eye(2) - fh["F"], fh["c"])
    e1 = bootstrap_ensemble(P[:1000], Bh, 1, 100, np.random.default_rng([s, 1]))
    e10 = bootstrap_ensemble(P[:1000], Bh, 10, 100, np.random.default_rng([s, 10]))
    grid_hat = full_grid(Bh, 720)[0]
    W1, W10 = fh["Sigma"], forecast_cov(fh["F"], fh["Sigma"], 10)
    for t in DAYS:
        u = U[t]
        a1 = u - (fit["c"] + fit["F"] @ u)
        a10 = u - (mu_hat + np.linalg.matrix_power(fit["F"], 10) @ (u - mu_hat))
        uh = Uh[t]
        ah1 = uh - (fh["c"] + fh["F"] @ uh)
        ah10 = uh - (muh + np.linalg.matrix_power(fh["F"], 10) @ (uh - muh))
        for mech, M, V, a, B, grid in [
            ("a0 one-step, B known, OLS formula (Prop. 4)", H.m_analytic_one_step(fit, u), V1, a1, TRUE_B, grid_true),
            ("a1 one-step, B known, VAR bootstrap", np.cov(H.a_draws(cs, Fs, u, 1), rowvar=False), V1, a1, TRUE_B, grid_true),
            ("b  10-step, B known, VAR bootstrap", np.cov(H.a_draws(cs, Fs, u, 10), rowvar=False), V10, a10, TRUE_B, grid_true),
            ("c1 one-step, B estimated, two-stage bootstrap", np.atleast_2d(e1.M(P[t])), W1, ah1, Bh, grid_hat),
            ("c2 10-step, B estimated, two-stage bootstrap (our M)", np.atleast_2d(e10.M(P[t])), W10, ah10, Bh, grid_hat),
        ]:
            rows.append({"scenario": scen, "seed": s, "t": t, "mechanism": mech, **H.spectral(M, V),
                         **H.ranking_change(a, V, M, B, C_HALF, grid)})
    return pd.DataFrame(rows)


def _sim_U(rng, n, F, sigmas):
    """Spread path with a (possibly time-varying) shock covariance sigmas[t]."""
    U = np.zeros((n, 2))
    for t in range(1, n):
        U[t] = F @ U[t - 1] + np.linalg.cholesky(sigmas[t]) @ rng.normal(size=2)
    return U


def _extra_seed(s):
    """Mechanisms d (heteroskedastic), e (unequal histories), f (regime instability), with controls."""
    rng = np.random.default_rng([s, 99])
    Fh = SCEN["homogeneous"]
    calm = np.array([[0.36, 0.144], [0.144, 0.64]])
    storm = np.array([[1.44, -0.24], [-0.24, 0.25]])  # sd (1.2, 0.5), corr -0.4: a different SHAPE
    grid = full_grid(TRUE_B, 720)[0]
    rows = []

    def rec(mech, M, V, a):
        rows.append({"scenario": "homogeneous", "seed": s, "mechanism": mech, **H.spectral(M, V), **H.ranking_change(a, V, M, TRUE_B, C_HALF, grid)})

    # d: heteroskedastic innovations. V_t = residual covariance over the last 60 days (today's risk);
    #    M = homoskedastic OLS formula (sample-average shape) and the White sandwich.
    for label, regime in [("d  heteroskedastic shocks (calm/storm blocks of 125 days)", True), ("d0 control: homoskedastic shocks", False)]:
        sig = [storm if (regime and (t // 125) % 2) else calm for t in range(1260)]
        U = _sim_U(rng, 1260, Fh, sig)
        fit = H.var_ols(U[:1000])
        X, E, XtXi = fit["X"], fit["resid"], fit["XtX_inv"]
        for t in DAYS:
            u = U[t]
            res = U[t - 59 : t + 1] - (fit["c"] + U[t - 60 : t] @ fit["F"].T)
            Vt = res.T @ res / 59
            x0 = np.r_[1.0, u]
            ell = X @ XtXi @ x0
            M_hc = (E * ell[:, None] ** 2).T @ E
            a = u - (fit["c"] + fit["F"] @ u)
            rec(label + ": OLS-formula M vs today's V", H.m_analytic_one_step(fit, u), Vt, a)
            rec(label + ": sandwich M vs today's V", M_hc, Vt, a)

    # e: unequal histories. Spread 1 has 1000 days, spread 2 (the new asset) only the last 150.
    Fd = np.diag([0.90, 0.85])
    U = _sim_U(rng, 1260, Fd, [calm] * 1260)
    for label, h2 in [("e  unequal histories: new spread has 150 days, old has 1000", 150), ("e0 control: both 1000 days", 1000)]:
        fits = []
        for k, hist in [(0, 1000), (1, h2)]:
            y = U[1000 - hist + 1 : 1000, k]
            Xk = np.column_stack([np.ones(hist - 1), U[1000 - hist : 999, k]])
            XtXi = np.linalg.inv(Xk.T @ Xk)
            beta = XtXi @ Xk.T @ y
            fits.append({"beta": beta, "X": Xk, "XtXi": XtXi, "resid": y - Xk @ beta, "start": 1000 - hist + 1})
        ov = max(f["start"] for f in fits)
        r0 = fits[0]["resid"][ov - fits[0]["start"]:]
        r1 = fits[1]["resid"][ov - fits[1]["start"]:]
        Sig = np.cov(np.vstack([r0, r1]))
        for t in DAYS:
            u = U[t]
            ells = [f["X"] @ f["XtXi"] @ np.r_[1.0, u[k]] for k, f in enumerate(fits)]
            l0, l1 = ells[0][ov - fits[0]["start"]:], ells[1][ov - fits[1]["start"]:]
            M = np.array([[ells[0] @ ells[0] * Sig[0, 0], l0 @ l1 * Sig[0, 1]], [l0 @ l1 * Sig[0, 1], ells[1] @ ells[1] * Sig[1, 1]]])
            a = u - np.array([f["beta"][0] + f["beta"][1] * u[k] for k, f in enumerate(fits)])
            rec(label, M, Sig, a)

    # f: regime instability. F changes at day 600 inside the 1,000-day training window.
    #    Standard M (VAR bootstrap) vs an instability-aware M from 10 sub-window estimates.
    for label, F_after in [("f  regime break inside the training window (homogeneous -> very slow at day 600)", SCEN["very slow"]),
                           ("f0 control: no break", Fh)]:
        U = np.zeros((1260, 2))
        Lc = np.linalg.cholesky(calm)
        for t in range(1, 1260):
            U[t] = (Fh if t < 600 else F_after) @ U[t - 1] + Lc @ rng.normal(size=2)
        fit = H.var_ols(U[:1000])
        cs, Fs = H.var_bootstrap(U[:1000], fit, 300, rng)
        subs = [H.var_ols(U[k * 100 : (k + 1) * 100]) for k in range(10)]
        for t in DAYS:
            u = U[t]
            a = u - (fit["c"] + fit["F"] @ u)
            M_boot = np.cov(H.a_draws(cs, Fs, u, 1), rowvar=False)
            ak = np.array([u - (f_["c"] + f_["F"] @ u) for f_ in subs])
            M_inst = np.cov(ak, rowvar=False) / 10
            rec(label + ": standard bootstrap M", M_boot, fit["Sigma"], a)
            rec(label + ": sub-window (instability) M", M_inst, fit["Sigma"], a)
    return pd.DataFrame(rows)


def item45(n_seeds=60):
    with ProcessPoolExecutor(8) as ex:
        lad = pd.concat(list(ex.map(_ladder_seed, [(sc, s) for sc in SCEN for s in range(1, n_seeds + 1)])), ignore_index=True)
        ext = pd.concat(list(ex.map(_extra_seed, range(1, n_seeds + 1))), ignore_index=True)
    lad.to_csv(OUT / "item4_ladder_days.csv.gz", index=False)
    ext.to_csv(OUT / "item5_extra_days.csv.gz", index=False)
    allm = pd.concat([lad, ext], ignore_index=True)
    agg = allm.groupby(["mechanism", "scenario"], sort=False).agg(
        days=("ratio", "size"), ratio_median=("ratio", "median"), ratio_p10=("ratio", lambda x: x.quantile(0.1)),
        ratio_p90=("ratio", lambda x: x.quantile(0.9)), width_median=("width", "median"),
        change_rho_0_5=("change_0.5", "mean"), change_rho_1=("change_1", "mean"), change_rho_2=("change_2", "mean"),
        prop3_violations=("prop3_ok_1", lambda x: int((~x).sum()))).reset_index()
    agg["prop3_violations"] += allm.groupby(["mechanism", "scenario"], sort=False).apply(
        lambda x: int((~x["prop3_ok_0.5"]).sum() + (~x["prop3_ok_2"]).sum())).values
    agg.to_csv(OUT / "item45_summary.csv", index=False)
    print(agg.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


# --------------------------------------------------------------------------- item 5 check: the unequal-history M formula
def item5_mc(reps=4000):
    """Monte Carlo check of the unequal-history M formula at one fixed decision point."""
    rng = np.random.default_rng(5)
    Fd, calm = np.diag([0.90, 0.85]), np.array([[0.36, 0.144], [0.144, 0.64]])
    Lc = np.linalg.cholesky(calm)
    u0 = np.array([1.0, -1.0])
    errs, Ms = [], []
    for _ in range(reps):
        U = np.zeros((1000, 2))
        for t in range(1, 1000):
            U[t] = Fd @ U[t - 1] + Lc @ rng.normal(size=2)
        est, ells, starts = [], [], []
        for k, hist in [(0, 1000), (1, 150)]:
            y = U[1000 - hist + 1 :, k]
            Xk = np.column_stack([np.ones(hist - 1), U[1000 - hist : 999, k]])
            XtXi = np.linalg.inv(Xk.T @ Xk)
            b = XtXi @ Xk.T @ y
            est.append(b[0] + b[1] * u0[k])
            ells.append(Xk @ XtXi @ np.r_[1.0, u0[k]])
            starts.append(1000 - hist + 1)
        errs.append(np.array(est) - Fd @ u0)
        ov = max(starts)
        l0, l1 = ells[0][ov - starts[0]:], ells[1][ov - starts[1]:]
        Ms.append(np.array([[ells[0] @ ells[0] * calm[0, 0], l0 @ l1 * calm[0, 1]], [l0 @ l1 * calm[0, 1], ells[1] @ ells[1] * calm[1, 1]]]))
    emp, form = np.cov(np.array(errs), rowvar=False), np.mean(Ms, axis=0)
    s = {"reps": reps, "empirical_M": emp.tolist(), "formula_M_average": form.tolist(),
         "relative_frobenius_error": float(np.linalg.norm(emp - form) / np.linalg.norm(form)),
         "ratio_formula_vs_true_Sigma": H.spectral(form, calm)["ratio"]}
    save("item5_mc", s)
    print(json.dumps(s, indent=2))


# =============================================================================== item 6
def item6():
    """Collect the out-of-sample comparisons already run, in Gonzalo's format, and add the
    missing turnover for the P2 holdout (a reporting addition: no decision is re-made)."""
    from beyond_pairs.pilot import WINDOW, account_prop
    from pilot2_lib import load_panels
    from pilot2_strategy import sized
    from beyond_pairs.pilot2 import positions
    from pilot2_lib import group_trades

    rule = json.load(open(ROOT / "research" / "pilot2_rule.json"))
    panels = load_panels("full")
    tv = []
    for name, g in panels.items():
        if g["asset_class"] not in rule["asset_classes"]:
            continue
        per_rule = []
        for r in rule["rules"]:
            tr = sized(group_trades(g, r), {"target_risk": None}, g["P"].shape[1])
            X = positions(tr, len(g["P"]), g["P"].shape[1], r["T"])
            d = account_prop(g["P"], X, WINDOW, g["bps"]).assign(date=g["dates"][WINDOW:])
            per_rule.append(d.set_index("date").turnover)
        tv.append(pd.concat(per_rule, axis=1).mean(axis=1).rename(name))
    T = pd.concat(tv, axis=1).fillna(0.0).mean(axis=1)
    hold = T.loc[rule["holdout"][0]:]
    dev = T.loc[:"2022-12-31"]
    s = {"p2_turnover_per_year_holdout": float(hold.sum() / (len(hold) / 252)),
         "p2_turnover_per_year_development": float(dev.sum() / (len(dev) / 252)),
         "note": "turnover = traded notional per year as a multiple of total capital (equal capital per group, average over the 16 rules)"}
    save("item6", s)
    print(json.dumps(s, indent=2))


def figures():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ---- item 3: three regimes
    rhos = np.linspace(0, 2, 401)
    res = [H.global_opt(r, n=20_001) for r in rhos]
    ratio = np.array([h[1] / h[0] for h, _ in res])
    zs = np.array([z for _, z in res])
    z0 = np.array([H.gate_formulas(r)["z0"] for r in rhos])
    lo, hi = (2.025 - 0.15) / 2.8875, (2.025 + 0.15) / 2.8875
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    ax[0].plot(rhos, ratio, color="#1f4e79", lw=2)
    ax[0].axhline(0, color="k", lw=0.6)
    for x in (lo, hi):
        ax[0].axvline(x, color="#c0392b", ls="--", lw=1)
    ax[0].axvspan(lo, hi, color="#c0392b", alpha=0.08)
    ax[0].text(0.32, 0.62, "add new direction LONG", fontsize=9)
    ax[0].text(1.0, -0.06, "add it SHORT (hedge)", fontsize=9)
    ax[0].text(lo + 0.005, 0.35, f"excluded\n{lo:.5f} to {hi:.5f}", fontsize=8, color="#c0392b")
    ax[0].set_xlabel("rho")
    ax[0].set_ylabel("optimal h2 / h1 (global search)")
    ax[0].set_title("Gonzalo's Section 5 example: optimal exposure to the new direction", fontsize=10)
    ax[1].plot(rhos, z0, label="old basket z0 (formula)", color="#7f8c8d", lw=2)
    ax[1].plot(rhos, zs, label="best basket z* (global search)", color="#1f4e79", lw=1.5, ls="--")
    for x in (lo, hi):
        ax[1].axvline(x, color="#c0392b", ls="--", lw=1)
    ax[1].set_xlabel("rho")
    ax[1].set_ylabel("robust score")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Old vs best score: they touch exactly on the excluded band", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "item3_regimes.png", dpi=130)

    # ---- items 4-5: where non-proportionality comes from
    S = pd.read_csv(OUT / "item45_summary.csv")
    lad = S[S.mechanism.str.match(r"^(a0|a1|b |c1|c2)")]
    labels = ["a0 one-step\nOLS formula", "a1 one-step\nVAR bootstrap", "b  10-step\nVAR bootstrap", "c1 one-step\n+ B estimated", "c2 10-step\n+ B estimated\n(our M)"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
    x = np.arange(5)
    for k, (sc, col) in enumerate([("homogeneous", "#7fb3d5"), ("slow", "#2e86c1"), ("very slow", "#1b4f72")]):
        d = lad[lad.scenario == sc]
        ax[0].bar(x + (k - 1) * 0.27, d.ratio_median.values, 0.27, color=col, label=sc)
        ax[1].bar(x + (k - 1) * 0.27, d.change_rho_1.values, 0.27, color=col, label=sc)
    ax[0].axhline(1, color="k", lw=0.8, ls="--")
    ax[0].set_ylabel("median sqrt(lambda_max / lambda_min)\n(1 = M exactly proportional to V)")
    ax[1].set_ylabel("share of days the robust choice (rho = 1)\ndiffers from the nominal one")
    for a in ax:
        a.set_xticks(x, labels, fontsize=8)
        a.legend(fontsize=8)
    ax[0].set_title("Building M one cause at a time (B known -> B estimated)", fontsize=10)
    ax[1].set_title("Robust re-ranking appears only once M departs from cV", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "item45_ladder.png", dpi=130)
    print("saved figures")


if __name__ == "__main__":
    cmd = sys.argv[1]
    fns = {"item1": item1, "item2": item2, "item3": item3, "item3b": item3b, "item45": item45, "item5mc": item5_mc, "item6": item6,
           "figures": figures}
    for k in ([f for f in fns if f != "figures"] + ["figures"] if cmd == "all" else [cmd]):
        print(f"\n######## {k}", flush=True)
        fns[k]()
