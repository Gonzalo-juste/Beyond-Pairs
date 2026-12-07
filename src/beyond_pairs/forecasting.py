"""VAR(1) on the stationary spreads: the discrete-time multivariate OU.

    U_{t+1} = c + F U_t + eps,  eps ~ N(0, Sigma)

gives  m_T = mu + F^T (U_t - mu)  and  V_T = sum_{j<T} F^j Sigma (F^j)^T,
with mu = (I - F)^{-1} c. These are the discrete versions of the course's
m_T = mu + e^{-KT}(U_t - mu) and V_T = integral of e^{-Ks} Sigma Sigma^T e^{-K^T s} ds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import logm


@dataclass
class VAR1Fit:
    c: np.ndarray  # r
    F: np.ndarray  # r x r
    Sigma: np.ndarray  # r x r, residual covariance
    resid: np.ndarray  # (n-1) x r

    @property
    def mu(self) -> np.ndarray:
        """Long-run equilibrium of the spreads."""
        r = len(self.c)
        return np.linalg.solve(np.eye(r) - self.F, self.c)

    @property
    def is_stable(self) -> bool:
        return bool(np.max(np.abs(np.linalg.eigvals(self.F))) < 1)


def fit_var1(U: np.ndarray) -> VAR1Fit:
    """Ordinary least squares, one equation per spread (same regressors)."""
    U = np.asarray(U, dtype=float)
    Y = U[1:]
    X = np.column_stack([np.ones(len(Y)), U[:-1]])
    coef, *_ = np.linalg.lstsq(X, Y, rcond=None)  # (1+r) x r
    c = coef[0]
    F = coef[1:].T  # row i = equation for spread i
    resid = Y - X @ coef
    dof = len(Y) - X.shape[1]
    Sigma = resid.T @ resid / dof
    return VAR1Fit(c=c, F=F, Sigma=Sigma, resid=resid)


def forecast_mean(fit: VAR1Fit, u_t: np.ndarray, T: int) -> np.ndarray:
    """m_T = mu + F^T (u_t - mu)."""
    mu = fit.mu
    return mu + np.linalg.matrix_power(fit.F, T) @ (np.asarray(u_t) - mu)


def forecast_cov(F: np.ndarray, Sigma: np.ndarray, T: int) -> np.ndarray:
    """V_T = sum_{j=0}^{T-1} F^j Sigma (F^j)^T  (market-risk covariance)."""
    r = F.shape[0]
    V = np.zeros((r, r))
    Fj = np.eye(r)
    for _ in range(T):
        V += Fj @ Sigma @ Fj.T
        Fj = F @ Fj
    return V


def implied_K(F: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Continuous-time reversion matrix K with e^{-K dt} = F."""
    return np.real(-logm(F) / dt)


def half_lives(F: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Half-life (days) along each eigen-direction of F, slowest first."""
    lam = np.sort(np.abs(np.linalg.eigvals(F)))[::-1]
    return -np.log(2) * dt / np.log(lam)
