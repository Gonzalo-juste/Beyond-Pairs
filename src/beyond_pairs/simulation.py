"""Synthetic N-asset market with known cointegration (Experiment A).

Two independent random walks X, Y are the common trends. Two stationary
spreads (Z, V) follow a VAR(1). The four observable prices are

    A = X
    B = Y
    C = X + Y + Z
    D = 2X - Y + V

so the true cointegrating vectors are C - A - B = Z and D - 2A + B = V
(rank 2). No pair of assets is cointegrated. See research/spec.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.linalg import solve_discrete_lyapunov

ASSETS = ["A", "B", "C", "D"]
SPREADS = ["Z", "V"]

# Rows = assets (A, B, C, D); columns = cointegrating vectors.
# Written so that the C and D rows form the identity matrix.
TRUE_B = np.array(
    [
        [-1.0, -2.0],  # A
        [-1.0, 1.0],  # B
        [1.0, 0.0],  # C
        [0.0, 1.0],  # D
    ]
)


@dataclass
class MarketParams:
    n_obs: int = 1500
    seed: int = 42
    x0: float = 100.0
    y0: float = 50.0
    sigma_x: float = 1.0
    sigma_y: float = 0.8
    # VAR(1) for the spreads: U_t = F U_{t-1} + eps_t
    F: np.ndarray = field(default_factory=lambda: np.array([[0.90, 0.05], [0.02, 0.85]]))
    shock_sd: tuple[float, float] = (0.6, 0.8)
    shock_corr: float = 0.3
    # Optional regime change: from day `break_at` on, the spreads follow F_after.
    F_after: np.ndarray | None = None
    break_at: int = 1250

    @property
    def Sigma_eps(self) -> np.ndarray:
        s1, s2 = self.shock_sd
        c = self.shock_corr * s1 * s2
        return np.array([[s1**2, c], [c, s2**2]])

    @property
    def stationary_cov(self) -> np.ndarray:
        """Long-run covariance of U, solving G = F G F^T + Sigma."""
        return solve_discrete_lyapunov(self.F, self.Sigma_eps)


@dataclass
class SyntheticMarket:
    prices: pd.DataFrame  # columns A, B, C, D  (all the estimator may see)
    trends: pd.DataFrame  # columns X, Y        (ground truth)
    spreads: pd.DataFrame  # columns Z, V        (ground truth)
    params: MarketParams


def simulate_market(params: MarketParams | None = None) -> SyntheticMarket:
    p = params or MarketParams()
    rng = np.random.default_rng(p.seed)
    n = p.n_obs

    for F in (p.F, p.F_after):
        if F is not None and np.max(np.abs(np.linalg.eigvals(F))) >= 1:
            raise ValueError("F must have all eigenvalues inside the unit circle")

    # Common trends: random walks.
    x = p.x0 + np.cumsum(rng.normal(0.0, p.sigma_x, n))
    y = p.y0 + np.cumsum(rng.normal(0.0, p.sigma_y, n))

    # Stationary spreads: VAR(1), started from its stationary distribution.
    chol = np.linalg.cholesky(p.Sigma_eps)
    u = np.empty((n, 2))
    u[0] = rng.multivariate_normal(np.zeros(2), p.stationary_cov)
    for t in range(1, n):
        F = p.F if (p.F_after is None or t < p.break_at) else p.F_after
        u[t] = F @ u[t - 1] + chol @ rng.standard_normal(2)
    z, v = u[:, 0], u[:, 1]

    prices = pd.DataFrame(
        {"A": x, "B": y, "C": x + y + z, "D": 2 * x - y + v}, columns=ASSETS
    )
    trends = pd.DataFrame({"X": x, "Y": y})
    spreads = pd.DataFrame(u, columns=SPREADS)
    return SyntheticMarket(prices=prices, trends=trends, spreads=spreads, params=p)


def train_test_split(df: pd.DataFrame, n_train: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split: no shuffling, ever."""
    return df.iloc[:n_train], df.iloc[n_train:]
