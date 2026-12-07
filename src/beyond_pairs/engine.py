"""Walk-forward probability engine: one decision per test day, scored on real P&L.

On each decision day t (using only data up to t):
  1. spreads u = B_hat^T P_t, expected fall a = u - m_T, market risk V = V_T
  2. estimation uncertainty M_t from the bootstrap ensemble (only if some rho > 0)
  3. for each rho: the direction h maximising Z_R, predicted P = Phi(Z_R)
  4. realised outcome: w = B_hat h,  P&L = w^T (P_t - P_{t+T}) - C(w)

Nothing about the future enters steps 1-3. Re-estimation happens every `refit`
days on an expanding window (walk_forward=True), or once at the split.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from beyond_pairs.cointegration import estimate_B
from beyond_pairs.costs import DEFAULT_HALF_SPREAD, gross_notional, round_trip_cost
from beyond_pairs.forecasting import VAR1Fit, fit_var1, forecast_cov, forecast_mean
from beyond_pairs.inclusion import full_grid, inclusion_test
from beyond_pairs.probability import best_direction, direction_grid, prob_profit, scores
from beyond_pairs.uncertainty import bootstrap_ensemble


def run_engine(
    P: np.ndarray,
    n_train: int = 1000,
    T: int = 10,
    refit: int = 50,
    walk_forward: bool = True,
    rhos: tuple[float, ...] = (0.0,),
    c: float = DEFAULT_HALF_SPREAD,
    n_boot: int = 100,
    seed: int = 0,
    oracle: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    exclude: tuple[int | None, ...] = (None,),
    kinks: bool = False,
) -> pd.DataFrame:
    """oracle = (B_true, F_true, Sigma_true): skip estimation and use the truth
    (spreads have mean 0), a benchmark no real trader could reach. M is then 0.

    exclude: universes to trade. None = all assets; j = asset j may not be held
    (then only the two baskets with w_j = 0 are feasible). For excluded-asset rows
    the Result 3 local test is also recorded ('incl_gain' > 0: adding j helps locally).
    kinks: add the exact asset-leaving-out directions to the full search grid."""
    P = np.asarray(P, dtype=float)
    n = len(P)
    last = n - T  # last decision day (exclusive): the outcome must exist
    grid = direction_grid()
    rng = np.random.default_rng(seed)
    need_M = oracle is None and any(rho > 0 for rho in rhos)
    step = refit if (walk_forward and oracle is None) else last - n_train

    rows = []
    base_grid = grid
    for start in range(n_train, last, step):
        stop = min(start + step, last)
        if oracle is None:
            B_hat = estimate_B(P[:start])
            U = P @ B_hat
            fit = fit_var1(U[:start])
        else:
            B_hat, F_true, S_true = oracle
            U = P @ B_hat
            fit = VAR1Fit(c=np.zeros(B_hat.shape[1]), F=F_true, Sigma=S_true, resid=np.empty((0, 2)))
        V = forecast_cov(fit.F, fit.Sigma, T)
        grid = full_grid(B_hat, len(base_grid))[0] if kinks else base_grid
        ens = bootstrap_ensemble(P[:start], B_hat, T, n_boot, rng) if need_M else None

        for t in range(start, stop):
            u = U[t]
            a = u - forecast_mean(fit, u, T)
            M = ens.M(P[t]) if need_M else None
            for rho in rhos:
                for excl in exclude:
                    gain = np.nan
                    if excl is None:
                        h, z = best_direction(a, V, B_hat, c, M, rho, grid)
                    else:
                        res = inclusion_test(a, V, B_hat, excl, c, M, rho)
                        h, z, gain = res["h0"], res["z0"], res["gain"]
                    w = B_hat @ h
                    cost = float(round_trip_cost(w, c))
                    pnl = float(w @ (P[t] - P[t + T]) - cost)
                    notional = float(gross_notional(w, P[t]))
                    rows.append(
                        {
                            "t": t,
                            "rho": rho,
                            "excl": -1 if excl is None else excl,
                            "incl_gain": gain,
                            "h1": h[0],
                            "h2": h[1],
                            "z": z,
                            "z_nominal": float(scores(h, a, V, B_hat, c)[0]),
                            "p_pred": float(prob_profit(z)),
                            "p_nominal": float(prob_profit(scores(h, a, V, B_hat, c)[0])),
                            "exp_gross": float(h @ a),
                            "cost": cost,
                            "pnl": pnl,
                            "notional": notional,
                            "ret_bp": 1e4 * pnl / notional,  # return on gross capital, basis points
                            "win": pnl > 0,
                            "refit_day": start,
                        }
                    )
    return pd.DataFrame(rows)


def calibration_table(df: pd.DataFrame, col: str = "p_pred", bins=None) -> pd.DataFrame:
    """Bucket the predicted probabilities and compare with the realised win rate."""
    bins = np.linspace(0, 1, 11) if bins is None else bins
    cut = pd.cut(df[col], bins, include_lowest=True)
    g = df.groupby(cut, observed=True)
    return pd.DataFrame(
        {"n": g.size(), "predicted": g[col].mean(), "realised": g["win"].mean()}
    ).reset_index(names="bin")


def brier(df: pd.DataFrame, col: str = "p_pred") -> float:
    """Mean squared gap between predicted probability and outcome (lower = better)."""
    return float(np.mean((df[col] - df["win"].astype(float)) ** 2))
