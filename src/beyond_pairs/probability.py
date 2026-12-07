"""Probability of net profit: nominal score Z(h) and robust score Z_R(h).

Holding h means SHORT the spread h^T U (profit when it falls):

    Pi_T = h^T (U_t - U_{t+T}) - C(B h)
    Z(h)   = [h^T a - C(Bh)] / sqrt(h^T V h)
    Z_R(h) = [h^T a - C(Bh) - rho sqrt(h^T M h)] / sqrt(h^T V h)
    P(Pi_T > 0) = Phi(Z)             (Gaussian model, fixed horizon)

with a = U_t - m_T (expected fall of each spread), V = V_T (market risk),
M = covariance of the estimation error in a (estimation uncertainty).

Every term is degree-1 in h, so Z(lambda h) = Z(h) for lambda > 0: only the
DIRECTION of h matters for the score; scale only matters for P&L and limits.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from beyond_pairs.costs import DEFAULT_HALF_SPREAD, round_trip_cost


def direction_grid(n_angles: int = 360) -> np.ndarray:
    """Unit vectors h = (cos theta, sin theta) around the circle (rank r = 2).

    Covers both signs, so 'short the spread' and 'long the spread' are both searched.
    """
    theta = np.linspace(0.0, 2 * np.pi, n_angles, endpoint=False)
    return np.column_stack([np.cos(theta), np.sin(theta)])


def _quad(H: np.ndarray, S: np.ndarray) -> np.ndarray:
    """h^T S h for every row h of H."""
    return np.einsum("ki,ij,kj->k", H, S, H)


def scores(
    H: np.ndarray,
    a: np.ndarray,
    V: np.ndarray,
    B: np.ndarray,
    c: float | np.ndarray = DEFAULT_HALF_SPREAD,
    M: np.ndarray | None = None,
    rho: float = 0.0,
) -> np.ndarray:
    """Z_R(h) for each row of H (equals Z(h) when rho = 0 or M is None)."""
    H = np.atleast_2d(H)
    gross = H @ a
    cost = round_trip_cost(H @ B.T, c)
    risk = np.sqrt(_quad(H, V))
    penalty = 0.0 if (rho == 0 or M is None) else rho * np.sqrt(np.clip(_quad(H, M), 0, None))
    return (gross - cost - penalty) / risk


def prob_profit(z: np.ndarray | float) -> np.ndarray | float:
    return norm.cdf(z)


def best_direction(a, V, B, c=DEFAULT_HALF_SPREAD, M=None, rho=0.0, grid=None):
    """Grid search for the h that maximises Z_R. Returns (h, Z_R(h))."""
    grid = direction_grid() if grid is None else grid
    z = scores(grid, a, V, B, c, M, rho)
    i = int(np.argmax(z))
    return grid[i], float(z[i])


def uncertainty_ratio(h: np.ndarray, M: np.ndarray, V: np.ndarray) -> float:
    """u(h) = sqrt(h^T M h) / sqrt(h^T V h), so that Z_R = Z - rho u."""
    return float(np.sqrt(h @ M @ h) / np.sqrt(h @ V @ h))


def switching_threshold(zA: float, zB: float, uA: float, uB: float) -> float:
    """rho* = (Z_A - Z_B) / (u_A - u_B): above it, B outranks A (Result 2)."""
    return (zA - zB) / (uA - uB)
