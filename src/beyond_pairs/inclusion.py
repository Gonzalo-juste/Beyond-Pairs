"""Marginal asset inclusion (Result 3) and the optional-asset comparison (Result 4).

Setting (rank r = 2, n = 4 assets): a basket is h in spread space, positions w = B h.
A basket that leaves asset j out has w_j = (B h)_j = 0. That is ONE linear condition
on h, so for each j there is exactly one such direction (up to sign):

    h_j  proportional to  (B[j, 1], -B[j, 0])

e.g. for the true B, leaving out A gives w = (0, 3, -2, 1), i.e. 3B - 2C + D.
These 2n directions are where the cost C(Bh) = 2c sum |w_i| has a kink.

Result 3 (local inclusion test). Start from a basket h0 with w_j = 0 and move
toward including asset j:  h(u) = h0 + u d,  u >= 0.  The one-sided derivative is

    dZ_R/du (0+) = [ d.a  -  C'(Bh0; Bd)  -  rho (d M h0)/sqrt(h0 M h0) ] / S
                   -  N (d V h0) / S^3

with N = numerator of Z_R at h0, S = sqrt(h0 V h0) and
C'(w; delta) = 2c sum_i ( sign(w_i) delta_i  if w_i != 0,  |delta_i|  if w_i = 0 ).
The four pieces are: incremental profit, incremental cost, change in estimation
uncertainty, change in covariance risk. Because of the |w_j| kink, asset j costs
2c|delta_j| whichever sign we add it with, so the two one-sided derivatives do not
cancel:  dZ(+d) + dZ(-d) = -4c|delta_j| / S < 0.  Hence BOTH can be negative: then
leaving j out is a local optimum (a "no-inclusion band" whose width grows with c).

Result 4 (optional asset). Allowing asset j enlarges the feasible set, so the
optimum score can only rise:  max over all h  >=  max over h with w_j = 0.
That is a statement about the score the model computes. With TRUE parameters the
score is the true probability of profit, so the oracle cannot get worse. With
ESTIMATED parameters it is only the model's belief, so realised results can.
"""

from __future__ import annotations

import numpy as np

from beyond_pairs.costs import DEFAULT_HALF_SPREAD, round_trip_cost
from beyond_pairs.probability import _quad, direction_grid, scores

TOL = 1e-12


# --------------------------------------------------------------------------- baskets without asset j
def exclusion_direction(B: np.ndarray, j: int) -> np.ndarray:
    """Unit h with (B h)_j = 0 (one of its two signs)."""
    h = np.array([B[j, 1], -B[j, 0]], dtype=float)
    norm = np.linalg.norm(h)
    if norm < TOL:
        raise ValueError(f"asset {j} is in no spread; every basket already excludes it")
    return h / norm


def kink_directions(B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All 2n directions that leave one asset out, and which asset each leaves out."""
    H, which = [], []
    for j in range(B.shape[0]):
        h = exclusion_direction(B, j)
        H += [h, -h]
        which += [j, j]
    return np.array(H), np.array(which)


def best_without(a, V, B, j, c=DEFAULT_HALF_SPREAD, M=None, rho=0.0):
    """Best basket that may NOT hold asset j: only +h_j or -h_j are feasible."""
    h = exclusion_direction(B, j)
    H = np.vstack([h, -h])
    z = scores(H, a, V, B, c, M, rho)
    i = int(np.argmax(z))
    return H[i], float(z[i])


def full_grid(B: np.ndarray, n_angles: int = 360) -> tuple[np.ndarray, np.ndarray]:
    """Exact kink directions plus an angle grid (label -1 = ordinary grid point).

    Grid angles that coincide with a kink (e.g. 45 and 225 deg for the true B) are
    dropped: otherwise rounding in the last digit can make the grid copy win the
    argmax and the corner would not be recognised.
    """
    K, which = kink_directions(B)
    G = direction_grid(n_angles)
    G = G[np.min(np.linalg.norm(G[:, None, :] - K[None, :, :], axis=2), axis=1) > 1e-9]
    return np.vstack([K, G]), np.concatenate([which, -np.ones(len(G), int)])


# --------------------------------------------------------------------------- Result 3
def inclusion_directions(h0: np.ndarray, B: np.ndarray, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale h0 to unit gross position (sum |w| = 1) and return (h0, d_long, d_short).

    d is perpendicular to h0 (moving along h0 itself only rescales the basket, which
    leaves Z_R unchanged) and scaled so that one unit of u adds exactly +1 (long) or
    -1 (short) unit of asset j.
    """
    h0 = h0 / np.sum(np.abs(B @ h0))
    p = np.array([-h0[1], h0[0]])
    d = p / (B @ p)[j]
    return h0, d, -d


def cost_directional_derivative(w: np.ndarray, delta: np.ndarray, c=DEFAULT_HALF_SPREAD) -> float:
    """C'(w; delta) = lim_{u -> 0+} [C(w + u delta) - C(w)] / u."""
    c = np.broadcast_to(np.asarray(c, dtype=float), w.shape)
    zero = np.abs(w) <= 1e-12 * max(1.0, np.abs(w).max())
    return float(2.0 * np.sum(np.where(zero, c * np.abs(delta), c * np.sign(w) * delta)))


def inclusion_derivative(h0, d, a, V, B, c=DEFAULT_HALF_SPREAD, M=None, rho=0.0) -> dict:
    """One-sided derivative of Z_R along h0 + u d at u = 0+, split into four pieces."""
    S = float(np.sqrt(h0 @ V @ h0))
    w0, dw = B @ h0, B @ d
    use_M = M is not None and rho != 0
    unc0 = float(np.sqrt(max(h0 @ M @ h0, 0.0))) if use_M else 0.0
    N = float(h0 @ a - round_trip_cost(w0, c) - rho * unc0)

    profit = float(d @ a) / S
    cost = -cost_directional_derivative(w0, dw, c) / S
    uncertainty = -rho * float(d @ M @ h0) / unc0 / S if (use_M and unc0 > 0) else 0.0
    risk = -N * float(d @ V @ h0) / S**3
    return {
        "profit": profit,
        "cost": cost,
        "uncertainty": uncertainty,
        "risk": risk,
        "total": profit + cost + uncertainty + risk,
    }


def inclusion_test(a, V, B, j, c=DEFAULT_HALF_SPREAD, M=None, rho=0.0) -> dict:
    """Result 3 applied at the best basket without asset j.

    Returns the restricted basket, its score, and the one-sided derivatives for
    adding j long and short. 'gain' = the larger of the two: > 0 means adding j
    improves Z_R locally; <= 0 means leaving j out is a local optimum.
    """
    h0, z0 = best_without(a, V, B, j, c, M, rho)
    h0, d_long, d_short = inclusion_directions(h0, B, j)
    long_ = inclusion_derivative(h0, d_long, a, V, B, c, M, rho)
    short = inclusion_derivative(h0, d_short, a, V, B, c, M, rho)
    return {"h0": h0, "z0": z0, "long": long_, "short": short,
            "gain": max(long_["total"], short["total"])}


# --------------------------------------------------------------------------- global optimum with exact corners
def best_with_support(a, V, B, c=DEFAULT_HALF_SPREAD, M=None, rho=0.0, n_angles=1440):
    """Global best basket over the circle, with the kinks as exact candidates.

    Returns (h, z, excluded): excluded = j if the optimum is the corner that leaves
    asset j out AND both one-sided derivatives there are <= 0 (it really is a local
    maximum, Result 3), else None (all assets used).
    """
    H, which = full_grid(B, n_angles)
    z = scores(H, a, V, B, c, M, rho)
    i = int(np.argmax(z))
    excluded = None
    if which[i] >= 0:
        j = int(which[i])
        h0, dl, ds = inclusion_directions(H[i], B, j)
        gl = inclusion_derivative(h0, dl, a, V, B, c, M, rho)["total"]
        gs = inclusion_derivative(h0, ds, a, V, B, c, M, rho)["total"]
        if max(gl, gs) <= 1e-9:
            excluded = j
    return H[i], float(z[i]), excluded


def support_map(A_pts, V, B, c=DEFAULT_HALF_SPREAD, M=None, rho=0.0, n_angles=1440, chunk=2000):
    """best_with_support for many expected-fall vectors a (rows of A_pts), vectorised.

    Returns (z_best, excluded) with excluded = -1 when all assets are used.
    """
    H, which = full_grid(B, n_angles)
    cost = round_trip_cost(H @ B.T, c)
    risk = np.sqrt(_quad(H, V))
    pen = 0.0 if (M is None or rho == 0) else rho * np.sqrt(np.clip(_quad(H, M), 0, None))
    zbest = np.empty(len(A_pts))
    excl = np.full(len(A_pts), -1)
    for s in range(0, len(A_pts), chunk):
        A = A_pts[s : s + chunk]
        Z = (A @ H.T - cost - pen) / risk
        idx = Z.argmax(axis=1)
        zbest[s : s + chunk] = Z[np.arange(len(A)), idx]
        for k in np.flatnonzero(which[idx] >= 0):
            i = idx[k]
            j = int(which[i])
            h0, dl, ds = inclusion_directions(H[i], B, j)
            a = A[k]
            g = max(inclusion_derivative(h0, dl, a, V, B, c, M, rho)["total"],
                    inclusion_derivative(h0, ds, a, V, B, c, M, rho)["total"])
            if g <= 1e-9:
                excl[s + k] = j
    return zbest, excl
