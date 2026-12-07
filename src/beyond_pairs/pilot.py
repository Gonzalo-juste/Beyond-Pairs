"""Real-market pilot (research/pilot_plan.md): the four strategies on real prices.

New code only: the frozen modules are imported, never edited. Differences from the
simulated setup, all fixed in the plan before any data was seen:
  * rolling 1,000-day estimation window, refit every 50 days;
  * Johansen rank chosen at each refit (trace test, 5%), capped at 2; rank 0 = no new
    trades in that block; spreads normalised on the last r assets;
  * costs proportional to price: c_i = 5 bp x P_i per unit per side.
Implementation rules decided before the download: research/pilot_implementation.md.
"""

from __future__ import annotations

from contextlib import contextmanager
from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from beyond_pairs import uncertainty
from beyond_pairs.cointegration import estimate_B, johansen, normalise_on_rows
from beyond_pairs.forecasting import fit_var1, forecast_cov, forecast_mean
from beyond_pairs.inclusion import full_grid
from beyond_pairs.probability import best_direction, prob_profit, scores
from beyond_pairs.strategies import ENTRY_Z, _unit_gross, _zband

GROUPS = {
    "Gold": ["GLD", "GDX", "SLV", "GDXJ"],
    "Oil majors": ["XOM", "CVX", "COP", "BP"],
    "US banks": ["JPM", "BAC", "C", "WFC"],
    "US Treasury ETFs": ["SHY", "IEI", "IEF", "TLT"],
}
BACKUPS = {
    "Commodity-country ETFs": ["EWA", "EWC", "EWZ", "EZA"],
    "US utilities": ["DUK", "SO", "AEP", "ED"],
    "Railroads": ["UNP", "CSX", "NSC", "CNI"],
    "Consumer staples": ["KO", "PEP", "PG", "CL"],
}
START, END = "2015-01-01", "2024-12-31"
WINDOW, REFIT, T, P_ENTER, RHO, N_BOOT = 1000, 50, 10, 0.6, 0.5, 100
COST_BPS = 5.0
MAX_MISSING = 0.01


# --------------------------------------------------------------------------- estimation
def rank_and_B(H: np.ndarray, max_rank: int = 2):
    """Johansen rank (trace, 5%) on window H, capped; B normalised on the last r rows.
    Returns (r, B) with B = None when r = 0 or the normalisation is singular."""
    jo = johansen(pd.DataFrame(H), k_ar_diff=0)
    r = min(jo.rank_trace, max_rank)
    if r == 0:
        return 0, None
    rows = list(range(H.shape[1] - r, H.shape[1]))
    beta = jo.beta(r)
    if abs(np.linalg.det(beta[rows, :])) < 1e-12:
        return 0, None
    return r, normalise_on_rows(beta, rows)


@contextmanager
def _rows_for_bootstrap(rows):
    """Make the frozen bootstrap re-estimate B normalised on `rows` (it assumes C, D)."""
    original = uncertainty.estimate_B
    uncertainty.estimate_B = lambda prices, r=2: estimate_B(prices, r=r, rows=tuple(rows))
    try:
        yield
    finally:
        uncertainty.estimate_B = original


def unit_costs(p: np.ndarray, bps: float = COST_BPS) -> np.ndarray:
    return bps * 1e-4 * np.abs(p)


# --------------------------------------------------------------------------- accounting
def account_prop(P, X, start, bps=COST_BPS) -> pd.DataFrame:
    """Daily P&L on one unit of capital with costs = bps of the price traded."""
    Xp = np.vstack([np.zeros(P.shape[1]), X[start:]])
    dX = np.diff(Xp, axis=0)
    dP = P[start:] - P[start - 1 : -1]
    traded = np.sum(np.abs(dX) * np.abs(P[start:]), axis=1)
    return pd.DataFrame({
        "t": np.arange(start, len(P)),
        "ret": np.sum(Xp[:-1] * dP, axis=1) - bps * 1e-4 * traded,
        "turnover": traded,
        "invested": np.abs(Xp[:-1]).sum(axis=1) > 0,
    })


def trade_pnl_prop(P, X, e, x, bps=COST_BPS) -> float:
    """One round trip, charging its own entry, resizing and exit costs in full."""
    held = X[e:x]
    gross = float(np.sum(held * (P[e + 1 : x + 1] - P[e:x])))
    k = bps * 1e-4
    cost = np.sum(np.abs(held[0]) * P[e]) + np.sum(np.abs(held[-1]) * P[x])
    if len(held) > 1:
        cost += np.sum(np.abs(np.diff(held, axis=0)) * P[e + 1 : x])
    return gross - k * float(cost)


def _trades_frame(rows, P, X, bps) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=None if rows else ["entry", "exit"])
    df["pnl"] = [trade_pnl_prop(P, X, e, x, bps) for e, x in zip(df.entry, df.exit)]
    return df


# --------------------------------------------------------------------------- A: pairs
def pilot_pairs(P, start=WINDOW, window=WINDOW, refit=REFIT, bps=COST_BPS):
    n, k = P.shape
    X = np.zeros((n, k))
    trades, open_ = [], None
    state, pair = 0, None
    for s in range(start, n, refit):
        H = P[s - window : s]
        best = min(combinations(range(k), 2), key=lambda ij: coint(H[:, ij[0]], H[:, ij[1]])[1])
        i, j = best
        beta, alpha = np.polyfit(H[:, i], H[:, j], 1)
        v = np.zeros(k)
        v[j], v[i] = 1.0, -beta
        spread = P @ v - alpha
        if state != 0 and best != pair:
            trades.append({**open_, "exit": s})
            state, open_ = 0, None
        pair = best
        mu, sd = spread[s - window : s].mean(), spread[s - window : s].std(ddof=1)
        x = state * _unit_gross(v, P[s]) if state else np.zeros(k)
        for t in range(s, min(s + refit, n)):
            new = _zband(state, (spread[t] - mu) / sd) if t < n - 1 else 0
            if new != state:
                if state:
                    trades.append({**open_, "exit": t})
                x = new * _unit_gross(v, P[t])
                open_ = {"entry": t, "pair": f"{i}-{j}"} if new else None
                state = new
            X[t] = x
    return X, _trades_frame(trades, P, X, bps)


# --------------------------------------------------------------------------- B: basket z-score
def pilot_basket(P, start=WINDOW, window=WINDOW, refit=REFIT, bps=COST_BPS, ranks=None):
    n, k = P.shape
    X = np.zeros((n, k))
    trades, open_ = [], None
    states = np.zeros(0, int)
    for s in range(start, n, refit):
        r, B = rank_and_B(P[s - window : s])
        if ranks is not None:
            ranks.append(r)
        if r != len(states) and states.any():  # the set of spreads changed: close
            trades.append({**open_, "exit": s})
            open_ = None
        if r != len(states):
            states = np.zeros(r, int)
        if r == 0:
            X[s : min(s + refit, n)] = 0.0
            continue
        U = P @ B
        mu, sd = U[s - window : s].mean(axis=0), U[s - window : s].std(axis=0, ddof=1)
        x = _unit_gross(B @ (states / sd), P[s]) if states.any() else np.zeros(k)
        for t in range(s, min(s + refit, n)):
            z = (U[t] - mu) / sd
            new = np.array([_zband(states[q], z[q]) for q in range(r)]) if t < n - 1 else np.zeros(r, int)
            if (new != states).any():
                if states.any():
                    trades.append({**open_, "exit": t})
                x = _unit_gross(B @ (new / sd), P[t]) if new.any() else np.zeros(k)
                open_ = {"entry": t} if new.any() else None
                states = new
            X[t] = x
    return X, _trades_frame(trades, P, X, bps)


# --------------------------------------------------------------------------- C / D: probability
def pilot_prob(P, rho=0.0, start=WINDOW, window=WINDOW, refit=REFIT, bps=COST_BPS,
               p_enter=P_ENTER, n_boot=N_BOOT, seed=0, cache=None, log=None):
    n, k = P.shape
    X = np.zeros((n, k))
    trades = []
    cache = {} if cache is None else cache
    x, close_day, open_ = np.zeros(k), None, None
    for s in range(start, n, refit):
        if s not in cache:
            H = P[s - window : s]
            r, B = rank_and_B(H)
            e = {"r": r, "ens": None, "status": "rank 0" if r == 0 else "ok"}
            if r:
                U = P @ B
                fit = fit_var1(U[s - window : s])
                if not fit.is_stable:
                    e["status"] = "unstable VAR"
                else:
                    e.update(B=B, U=U, fit=fit, V=forecast_cov(fit.F, fit.Sigma, T),
                             grid=full_grid(B)[0] if r == 2 else np.array([[1.0], [-1.0]]),
                             rows=list(range(k - r, k)))
            cache[s] = e
        e = cache[s]
        tradable = e["status"] == "ok"
        if tradable and rho > 0 and e["ens"] is None:
            with _rows_for_bootstrap(e["rows"]):
                e["ens"] = uncertainty.bootstrap_ensemble(
                    P[s - window : s], e["B"], T, n_boot, np.random.default_rng([seed, s]))
        if log is not None:
            log.append({"block": s, "rank": e["r"], "status": e["status"]})
        for t in range(s, min(s + refit, n)):
            if close_day == t:
                trades.append({**open_, "exit": t})
                x, close_day, open_ = np.zeros(k), None, None
            if tradable and close_day is None and t + T <= n - 1:
                B, U, fit, V, grid = e["B"], e["U"], e["fit"], e["V"], e["grid"]
                a = U[t] - forecast_mean(fit, U[t], T)
                c = unit_costs(P[t], bps)
                M = np.atleast_2d(e["ens"].M(P[t])) if rho > 0 else None
                h, z = best_direction(a, V, B, c, M, rho, grid)
                if prob_profit(z) >= p_enter:
                    x = _unit_gross(-(B @ h), P[t])
                    close_day = t + T
                    open_ = {"entry": t, "p_pred": float(prob_profit(z)),
                             "p_nominal": float(prob_profit(scores(h, a, V, B, c)[0])), "rank": e["r"]}
            X[t] = x
    return X, _trades_frame(trades, P, X, bps)


# --------------------------------------------------------------------------- statistics
def hac_t(diff: np.ndarray, lags: int = 10) -> float:
    """Newey-West t-statistic of the mean of a daily return difference."""
    import statsmodels.api as sm

    d = np.asarray(diff, dtype=float)
    res = sm.OLS(d, np.ones_like(d)).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    return float(res.tvalues[0])


def eligibility(prices: pd.DataFrame, missing_share: float, n_first: int = WINDOW) -> dict:
    """Plan section 3: complete data, and Johansen rank >= 1 on the first window only."""
    out = {"missing_share": missing_share, "data_ok": missing_share <= MAX_MISSING}
    if not out["data_ok"] or len(prices) < n_first + 100:
        out.update(rank_first_window=None, eligible=False)
        return out
    jo = johansen(prices.iloc[:n_first].reset_index(drop=True), k_ar_diff=0)
    out.update(rank_first_window=int(jo.rank_trace),
               trace_stat_r0=float(jo.trace_stats[0]), crit95_r0=float(jo.trace_crit95[0]),
               eligible=jo.rank_trace >= 1)
    return out


__all__ = ["GROUPS", "BACKUPS", "ENTRY_Z"]
