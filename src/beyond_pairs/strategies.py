"""Experiment C: four strategies run through ONE chronological backtest.

    A  pairs z-score          best Engle-Granger pair, hedge ratio by OLS, z-score bands
    B  N-asset z-score        Johansen spreads, each traded with the same z-score bands
    C  probability selection  best basket by Z = [h.a - C(Bh)] / sqrt(hVh); trade if Phi(Z) >= p*
    D  robust selection       same with Z_R (bootstrap M, size rho)

Common rules (so the comparison is fair):
  * walk-forward: every strategy refits every 50 days on an expanding window and
    sees only prices up to the decision day;
  * decisions use the close of day t and trade at that close (same for everyone);
  * every new or resized position has gross notional sum_i |x_i| P_i = 1 (one unit of
    capital), so daily P&L is a return on capital;
  * cost: half-spread c per unit of each asset traded (c = 0.02, as everywhere else);
  * daily accounting: pnl_t = x_{t-1}.(P_t - P_{t-1}) - c sum_i |x_t - x_{t-1}|,
    and everything is closed on the last day.

Z-score rules (A and B): enter when |z| > 2 (short the spread if z > 2, long if z < -2),
exit when z comes back inside +-0.5. C and D hold each trade exactly T days (the horizon
the probability refers to), then decide again.

Sign convention: x = units held (positive = long). Being SHORT the spread h^T U means
holding x = -B h.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint

from beyond_pairs.cointegration import estimate_B
from beyond_pairs.forecasting import fit_var1, forecast_cov, forecast_mean
from beyond_pairs.inclusion import full_grid
from beyond_pairs.probability import best_direction, prob_profit, scores
from beyond_pairs.uncertainty import bootstrap_ensemble

ENTRY_Z, EXIT_Z = 2.0, 0.5


def _unit_gross(v: np.ndarray, p: np.ndarray) -> np.ndarray:
    g = float(np.sum(np.abs(v) * np.abs(p)))
    return v / g if g > 0 else v * 0.0


def _zband(state: int, z: float) -> int:
    """Hysteresis rule: +1 = long the spread, -1 = short, 0 = flat."""
    if state == 0:
        return -1 if z > ENTRY_Z else (1 if z < -ENTRY_Z else 0)
    if state == -1:
        return 0 if z < EXIT_Z else -1
    return 0 if z > -EXIT_Z else 1


class _Trades:
    """Collects round trips (entry day, exit day, extra info). P&L is filled in later
    from the units actually held, see trade_pnl."""

    def __init__(self):
        self.rows, self.open = [], None

    def start(self, t, **info):
        self.open = {"entry": t, **info}

    def stop(self, t):
        if self.open is not None:
            self.rows.append({**self.open, "exit": t})
            self.open = None

    def frame(self, P, X, c) -> pd.DataFrame:
        df = pd.DataFrame(self.rows, columns=["entry", "exit"] if not self.rows else None)
        df["pnl"] = [trade_pnl(P, X, e, x, c) for e, x in zip(df.entry, df.exit)]
        return df


def trade_pnl(P, X, entry, exit, c):
    """P&L of one round trip, charging its own entry, resizing and exit costs in full
    (a trade's cost is not netted against a neighbouring trade)."""
    held = X[entry:exit]
    gross = float(np.sum(held * (P[entry + 1 : exit + 1] - P[entry:exit])))
    resize = float(np.sum(np.abs(np.diff(held, axis=0)))) if len(held) > 1 else 0.0
    return gross - c * (np.abs(held[0]).sum() + resize + np.abs(held[-1]).sum())


# --------------------------------------------------------------------------- A: pairs
def pairs_zscore(P, n_train=1000, refit=50, c=0.02, lookback=None, cache=None):
    """Pick the pair with the smallest Engle-Granger p-value at each refit.

    lookback=None: z uses the mean/sd of the spread over the whole training window.
    lookback=L: z uses a rolling L-day mean/sd (adapts if the pair drifts).
    """
    n, k = P.shape
    X = np.zeros((n, k))
    trades = _Trades()
    state, pair, v = 0, None, None
    for start in range(n_train, n, refit):
        stop = min(start + refit, n)
        H = P[:start]
        if cache is None or start not in cache:
            best = min(combinations(range(k), 2), key=lambda ij: coint(H[:, ij[0]], H[:, ij[1]])[1])
            fitted = (best, *np.polyfit(H[:, best[0]], H[:, best[1]], 1))
            if cache is not None:
                cache[start] = fitted
        best, beta, alpha = cache[start] if cache is not None else fitted
        i, j = best
        new_v = np.zeros(k)
        new_v[j], new_v[i] = 1.0, -beta
        s_all = P @ new_v - alpha
        if state != 0 and best != pair:  # pair changed: close the old one
            trades.stop(start)
            state = 0
        pair, v = best, new_v
        mu, sd = s_all[:start].mean(), s_all[:start].std(ddof=1)
        x = state * _unit_gross(v, P[start]) if state != 0 else np.zeros(k)  # resize to new hedge
        for t in range(start, stop):
            if lookback:
                w = s_all[t - lookback + 1 : t + 1]
                mu, sd = w.mean(), w.std(ddof=1)
            new = _zband(state, (s_all[t] - mu) / sd) if t < n - 1 else 0
            if new != state:
                if state != 0:
                    trades.stop(t)
                x = new * _unit_gross(v, P[t])
                if new != 0:
                    trades.start(t, pair=f"{'ABCD'[i]}-{'ABCD'[j]}")
                state = new
            X[t] = x
    return X, trades.frame(P, X, c)


# --------------------------------------------------------------------------- B: N-asset z-score
def basket_zscore(P, n_train=1000, refit=50, c=0.02):
    """Trade each Johansen spread with the z-score bands; spreads weighted 1/sd."""
    n, k = P.shape
    X = np.zeros((n, k))
    trades = _Trades()
    states = None
    for start in range(n_train, n, refit):
        stop = min(start + refit, n)
        B = estimate_B(P[:start])
        U = P @ B
        mu, sd = U[:start].mean(axis=0), U[:start].std(axis=0, ddof=1)
        r = B.shape[1]
        states = np.zeros(r, int) if states is None else states
        target = lambda s, t: _unit_gross(B @ (s / sd), P[t])  # noqa: E731
        x = target(states, start) if states.any() else np.zeros(k)
        for t in range(start, stop):
            z = (U[t] - mu) / sd
            new = np.array([_zband(states[q], z[q]) for q in range(r)]) if t < n - 1 else np.zeros(r, int)
            if (new != states).any():
                was_open = states.any()
                if was_open:
                    trades.stop(t)
                x = target(new, t) if new.any() else np.zeros(k)
                if new.any():
                    trades.start(t, legs=int(np.count_nonzero(new)))
                states = new
            X[t] = x
    return X, trades.frame(P, X, c)


# --------------------------------------------------------------------------- C / D: probability
def probability_selection(P, n_train=1000, refit=50, c=0.02, T=10, p_enter=0.6,
                          rho=0.0, n_boot=100, seed=0, cache=None):
    """Open the best basket when Phi(Z_R) >= p_enter, hold exactly T days, close.

    cache: optional dict shared between calls on the SAME prices, so that C and the
    D variants reuse one set of estimates (B, VAR, bootstrap) per refit.
    """
    n, k = P.shape
    X = np.zeros((n, k))
    trades = _Trades()
    cache = {} if cache is None else cache
    x, close_day = np.zeros(k), None
    for start in range(n_train, n, refit):
        stop = min(start + refit, n)
        if start not in cache:
            B = estimate_B(P[:start])
            fit = fit_var1((P @ B)[:start])
            cache[start] = {"B": B, "U": P @ B, "fit": fit, "V": forecast_cov(fit.F, fit.Sigma, T),
                            "grid": full_grid(B)[0], "ens": None}
        e = cache[start]
        B, U, fit, V, grid = e["B"], e["U"], e["fit"], e["V"], e["grid"]
        if rho > 0 and e["ens"] is None:
            e["ens"] = bootstrap_ensemble(P[:start], B, T, n_boot, np.random.default_rng([seed, start]))
        ens = e["ens"] if rho > 0 else None
        for t in range(start, stop):
            if close_day == t:
                trades.stop(t)
                x, close_day = np.zeros(k), None
            if close_day is None and t + T <= n - 1:
                a = U[t] - forecast_mean(fit, U[t], T)
                M = ens.M(P[t]) if ens is not None else None
                h, z = best_direction(a, V, B, c, M, rho, grid)
                if prob_profit(z) >= p_enter:
                    x = _unit_gross(-(B @ h), P[t])
                    close_day = t + T
                    trades.start(t, p_pred=float(prob_profit(z)),
                                 p_nominal=float(prob_profit(scores(h, a, V, B, c)[0])))
            X[t] = x
    return X, trades.frame(P, X, c)


# --------------------------------------------------------------------------- common accounting
def account(P, X, n_train=1000, c=0.02) -> pd.DataFrame:
    """Daily P&L on one unit of capital, from the units held at each close."""
    Xp = np.vstack([np.zeros(P.shape[1]), X[n_train:]])
    dX = np.diff(Xp, axis=0)
    held = Xp[:-1]
    dP = P[n_train:] - P[n_train - 1 : -1]
    pnl = np.sum(held * dP, axis=1) - c * np.sum(np.abs(dX), axis=1)
    return pd.DataFrame({
        "t": np.arange(n_train, len(P)),
        "ret": pnl,
        "turnover": np.sum(np.abs(dX) * np.abs(P[n_train:]), axis=1),
        "invested": np.abs(held).sum(axis=1) > 0,
    })


def metrics(daily: pd.DataFrame, trades: pd.DataFrame) -> dict:
    r = daily.ret.values
    cum = np.cumsum(r)
    sd = r.std(ddof=1)
    return {
        "ann_return_pct": 100 * 252 * r.mean(),
        "ann_vol_pct": 100 * np.sqrt(252) * sd,
        "sharpe": np.sqrt(252) * r.mean() / sd if sd > 0 else 0.0,
        "max_dd_pct": 100 * float(np.max(np.maximum.accumulate(np.concatenate([[0], cum]))[1:] - cum)),
        "turnover_per_year": 252 * daily.turnover.mean(),
        "time_in_market": daily.invested.mean(),
        "n_trades": len(trades),
        "trade_win": trades.pnl.gt(0).mean() if len(trades) else np.nan,
        "avg_hold_days": (trades.exit - trades.entry).mean() if len(trades) else np.nan,
    }
