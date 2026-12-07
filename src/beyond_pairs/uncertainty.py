"""Estimation-uncertainty matrix M by a two-stage bootstrap.

M answers: "if I had seen a different but equally likely history, how different
would my estimated expected spread fall a = U_t - m_T be?"

The leakage check showed that errors in the weights B matter as much as errors
in the VAR, so BOTH are re-estimated:

Stage 1 (weights). Fit the error-correction model on the training window,
    dP_t = A^T (U_{t-1} - u_bar) + eps_t,   U = P B_hat,
resample eps, rebuild whole price histories P*, and re-run Johansen on each to
get B*_b. Applying B*_b to the ACTUAL prices gives the spreads we would have
traded with those weights; their level is learnt from the actual training window,
so the leakage effect is included.

Stage 2 (dynamics). Fit a VAR(1) to those spreads, rebuild a spread history from
resampled VAR residuals, and refit it, giving (mu*_b, F*_b).

On decision day t:  a*_b = u*_b - [mu*_b + (F*_b)^T (u*_b - mu*_b)],  u*_b = B*_b^T P_t,
and M_t = covariance of a*_b over b.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from beyond_pairs.cointegration import estimate_B
from beyond_pairs.forecasting import fit_var1


@dataclass
class BootstrapEnsemble:
    B: np.ndarray  # (nb, n, r) weights per draw
    mu: np.ndarray  # (nb, r)
    FT: np.ndarray  # (nb, r, r)  F^T for the chosen horizon

    def a_draws(self, p_t: np.ndarray) -> np.ndarray:
        u = np.einsum("bnr,n->br", self.B, p_t)
        m = self.mu + np.einsum("brs,bs->br", self.FT, u - self.mu)
        return u - m

    def M(self, p_t: np.ndarray) -> np.ndarray:
        return np.cov(self.a_draws(p_t), rowvar=False)


def bootstrap_ensemble(
    P: np.ndarray, B_hat: np.ndarray, T: int, n_boot: int = 100, rng: np.random.Generator | None = None
) -> BootstrapEnsemble:
    rng = rng or np.random.default_rng(0)
    P = np.asarray(P, dtype=float)
    n, k = P.shape
    r = B_hat.shape[1]

    # Stage 1: error-correction fit on the actual window ----------------------
    U = P @ B_hat
    u_bar = U.mean(axis=0)
    X = U[:-1] - u_bar  # (n-1, r)
    dP = np.diff(P, axis=0)  # (n-1, k)
    A, *_ = np.linalg.lstsq(X, dP, rcond=None)  # (r, k)
    eps = dP - X @ A
    eps -= eps.mean(axis=0)  # no artificial drift in the rebuilt trends

    idx = rng.integers(0, n - 1, size=(n_boot, n - 1))
    P_star = np.empty((n_boot, n, k))
    P_star[:, 0] = P[0]
    for t in range(1, n):
        u_prev = P_star[:, t - 1] @ B_hat - u_bar
        P_star[:, t] = P_star[:, t - 1] + u_prev @ A + eps[idx[:, t - 1]]

    Bs, cs, Fs, res = [], [], [], []
    for b in range(n_boot):
        try:
            Bb = estimate_B(P_star[b], r=r)
        except np.linalg.LinAlgError:
            continue
        fit = fit_var1(P @ Bb)  # actual prices, bootstrap weights
        if not fit.is_stable:
            continue
        Bs.append(Bb)
        cs.append(fit.c)
        Fs.append(fit.F)
        res.append(fit.resid - fit.resid.mean(axis=0))
    Bs, cs, Fs, res = map(np.array, (Bs, cs, Fs, res))
    nb = len(Bs)

    # Stage 2: VAR residual bootstrap, vectorised over draws ------------------
    U0 = np.einsum("n,bnr->br", P[0], Bs)  # each draw starts at its own day-0 spread
    idx2 = rng.integers(0, n - 1, size=(nb, n - 1))
    U_star = np.empty((nb, n, r))
    U_star[:, 0] = U0
    for t in range(1, n):
        shock = res[np.arange(nb), idx2[:, t - 1]]
        U_star[:, t] = cs + np.einsum("brs,bs->br", Fs, U_star[:, t - 1]) + shock

    keep_B, mus, FTs = [], [], []
    for b in range(nb):
        fit2 = fit_var1(U_star[b])
        if not fit2.is_stable:
            continue
        keep_B.append(Bs[b])
        mus.append(fit2.mu)
        FTs.append(np.linalg.matrix_power(fit2.F, T))
    return BootstrapEnsemble(B=np.array(keep_B), mu=np.array(mus), FT=np.array(FTs))
