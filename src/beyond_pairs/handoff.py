"""Track B answers to Gonzalo's Track A report, section 11 (items 1-5).

Notation follows his report: B = [b1, b2], h = (x, y), Z_rho(h), his costs C(h) =
sum_j c_j |(Bh)_j| with c_j a ROUND-TRIP rate per unit. Our code uses a half-spread
c with C = 2 sum c |w|, so c_his = 2 c_ours everywhere below.

Frozen modules are imported, never edited.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.linalg import eigh, null_space
from statsmodels.tsa.stattools import adfuller

from beyond_pairs.cointegration import johansen, normalise_on_rows, subspace_angles_deg
from beyond_pairs.probability import scores

# =============================================================================== item 1: rank gate
#   r = 1 universe:  A = X, B = Y, C = X + Y + Z         (one stationary direction, b1)
#   case (i):   append D = 2X - Y + V   (only existing trends X, Y)
#   case (ii):  append D = X + W + V    (W = a NEW independent random walk)
GAMMA = {
    "base (A, B, C)": np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], float),
    "(i) D = 2X - Y + V": np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [2, -1, 0]], float),
    "(ii) D = X + W + V": np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 0, 1]], float),
}


def exact_cointegration_space(gamma: np.ndarray) -> np.ndarray:
    """Prices = gamma @ trends + stationary terms. A vector w is cointegrating iff
    w' gamma = 0, so the space is the left null space of gamma (columns = basis)."""
    return null_space(gamma.T)


def simulate_rank_universe(seed: int, n: int = 1000, case: str = "i") -> np.ndarray:
    """Prices of A, B, C (+ D for case 'i' or 'ii'); spreads Z, V from the homogeneous VAR."""
    rng = np.random.default_rng(seed)
    F = np.array([[0.90, 0.05], [0.02, 0.85]])
    S = np.array([[0.36, 0.144], [0.144, 0.64]])
    Lc = np.linalg.cholesky(S)
    X = 300 + np.cumsum(rng.normal(0, 1.0, n))
    Y = 200 + np.cumsum(rng.normal(0, 0.8, n))
    W = 250 + np.cumsum(rng.normal(0, 1.2, n))
    U = np.zeros((n, 2))
    U[0] = Lc @ rng.normal(size=2) * 2
    for t in range(1, n):
        U[t] = F @ U[t - 1] + Lc @ rng.normal(size=2)
    Z, V = U[:, 0], U[:, 1]
    cols = [X, Y, X + Y + Z]
    if case == "i":
        cols.append(2 * X - Y + V)
    elif case == "ii":
        cols.append(X + W + V)
    return np.column_stack(cols)


def rank_gate_seed(seed: int) -> dict:
    out = {"seed": seed}
    base = simulate_rank_universe(seed, case="base")
    out["rank_base"] = johansen(pd.DataFrame(base), k_ar_diff=0).rank_trace
    for case in ("i", "ii"):
        P = simulate_rank_universe(seed, case=case)
        jo = johansen(pd.DataFrame(P), k_ar_diff=0)
        out[f"rank_{case}"] = jo.rank_trace
        beta = jo.beta(2)
        b1 = beta[:, 0] / np.linalg.norm(beta[:, 0])
        out[f"D_weight_vec1_{case}"] = abs(b1[3])  # D's share in the strongest vector
        out[f"angle_vec1_to_b1_{case}"] = float(subspace_angles_deg(b1[:, None], np.array([[-1, -1, 1, 0.0]]).T)[0])
        s2 = P @ beta[:, 1]  # the 2nd Johansen direction, forced
        out[f"adf_p_vec2_{case}"] = float(adfuller(s2, maxlag=1, autolag=None)[1])
        if case == "i":
            Bh = normalise_on_rows(beta, [2, 3])
            out["angle_space_i"] = float(subspace_angles_deg(Bh, np.array([[-1, -1, 1, 0], [-2, 1, 0, 1.0]]).T).max())
    return out


# =============================================================================== item 2 / 3: Gonzalo's example
EX_B = np.array([[-1, -2], [-1, 1], [1, 0], [0, 1]], float)
EX_C = np.array([0.05, 0.05, 0.10, 0.15])  # his c_j: round-trip rate per unit
EX_A = np.array([2.0, 1.4])
EX_V = np.array([[4.0, -1.5], [-1.5, 5.0]])
EX_M = np.array([[0.25, 1.35], [1.35, 9.0]])


def cost_his(h: np.ndarray, B=EX_B, c=EX_C) -> np.ndarray:
    """His C(h) = sum_j c_j |(Bh)_j| (rows of h = baskets)."""
    return np.abs(np.atleast_2d(h) @ B.T) @ c


def cost_naive_spreads(h: np.ndarray, B=EX_B, c=EX_C) -> np.ndarray:
    """What NOT to do: cost each basis spread separately, sum_k |h_k| * sum_j c_j |B_jk|."""
    return np.abs(np.atleast_2d(h)) @ (np.abs(B).T @ c)


def z_his(H, rho, a=EX_A, V=EX_V, M=EX_M, B=EX_B, c=EX_C, cost=cost_his):
    H = np.atleast_2d(H)
    num = H @ a - cost(H, B, c) - rho * np.sqrt(np.einsum("ki,ij,kj->k", H, M, H))
    return num / np.sqrt(np.einsum("ki,ij,kj->k", H, V, H))


def gate_formulas(rho, a=EX_A, V=EX_V, M=EX_M, B=EX_B, c=EX_C) -> dict:
    """His eqs (7)-(9) at h0 = (1, 0)."""
    b1, b2 = B[:, 0], B[:, 1]
    active = b1 != 0
    C0 = float(np.sum(c * np.abs(b1)))
    L = float(np.sum(c[active] * np.sign(b1[active]) * b2[active]))
    q = float(np.sum(c[~active] * np.abs(b2[~active])))
    v1, v12, m1, m12 = V[0, 0], V[0, 1], M[0, 0], M[0, 1]
    z0 = (a[0] - C0 - rho * np.sqrt(m1)) / np.sqrt(v1)
    g = a[1] - L - rho * m12 / np.sqrt(m1) - z0 * v12 / np.sqrt(v1)
    return {"C0": C0, "L": L, "q": q, "z0": z0, "g": g}


def surplus_F(h, rho, z0, a=EX_A, V=EX_V, M=EX_M, B=EX_B, c=EX_C):
    h = np.atleast_2d(h)
    return (h @ a - cost_his(h, B, c) - rho * np.sqrt(np.einsum("ki,ij,kj->k", h, M, h))
            - z0 * np.sqrt(np.einsum("ki,ij,kj->k", h, V, h)))


def global_opt(rho, n=200_001, cost=cost_his, **kw):
    """Global max of Z over the circle: dense angle grid + golden refinement + the exact
    old basket h0 = (1, 0) as a candidate (the kink). Returns (h*, z*)."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    H = np.column_stack([np.cos(th), np.sin(th)])
    z = z_his(H, rho, cost=cost, **kw)
    i = int(np.argmax(z))
    lo, hi = th[i] - 2 * np.pi / n, th[i] + 2 * np.pi / n
    f = lambda t: -z_his(np.array([np.cos(t), np.sin(t)]), rho, cost=cost, **kw)[0]  # noqa: E731
    gr = (np.sqrt(5) - 1) / 2
    for _ in range(80):
        m1, m2 = hi - gr * (hi - lo), lo + gr * (hi - lo)
        if f(m1) < f(m2):
            hi = m2
        else:
            lo = m1
    t = (lo + hi) / 2
    cand = [(np.array([np.cos(t), np.sin(t)]), -f(t)), (np.array([1.0, 0.0]), z_his(np.array([1.0, 0.0]), rho, cost=cost, **kw)[0])]
    h, zbest = max(cand, key=lambda x: x[1])
    return h, float(zbest)


def regime_numeric(rho, tol=1e-12, **kw) -> int:
    """+1 / 0 / -1 = new direction long / excluded / short, from the GLOBAL optimiser only."""
    h, z = global_opt(rho, **kw)
    z0 = z_his(np.array([1.0, 0.0]), rho, **kw)[0]
    if z <= z0 + tol:
        return 0
    return int(np.sign(h[1] / h[0]))


def crossing_by_bisection(lo, hi, which: str, fd_eps=1e-7) -> float:
    """Boundary located from finite-difference one-sided derivatives of F at h0
    (positive => that side improves). Independent of the closed-form g and q."""
    def side_improves(rho):
        z0 = gate_formulas(rho)["z0"]
        h0 = np.array([1.0, 0.0])
        e = np.array([0.0, 1.0]) if which == "long" else np.array([0.0, -1.0])
        return (surplus_F(h0 + fd_eps * e, rho, z0)[0] - surplus_F(h0, rho, z0)[0]) / fd_eps > 0

    target = side_improves(lo)
    for _ in range(60):
        mid = (lo + hi) / 2
        if side_improves(mid) == target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# =============================================================================== items 4-5: M and V
def var_ols(U: np.ndarray) -> dict:
    """VAR(1) with intercept by OLS: U_t = c + F U_{t-1} + e_t."""
    X = np.column_stack([np.ones(len(U) - 1), U[:-1]])
    Y = U[1:]
    XtX_inv = np.linalg.inv(X.T @ X)
    A = XtX_inv @ X.T @ Y  # (1 + r) x r
    E = Y - X @ A
    S = E.T @ E / (len(Y) - X.shape[1])
    return {"c": A[0], "F": A[1:].T, "Sigma": S, "resid": E, "XtX_inv": XtX_inv, "X": X}


def m_analytic_one_step(fit: dict, u_t: np.ndarray) -> np.ndarray:
    """Gonzalo's Proposition 4: M = (x0' (X'X)^-1 x0) * Sigma with x0 = (1, u_t)."""
    x0 = np.r_[1.0, u_t]
    return float(x0 @ fit["XtX_inv"] @ x0) * fit["Sigma"]


def var_bootstrap(U: np.ndarray, fit: dict, n_boot: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """VAR-only residual bootstrap (B known): rebuild paths, refit c and F per draw."""
    n, r = U.shape
    E = fit["resid"] - fit["resid"].mean(axis=0)
    idx = rng.integers(0, len(E), size=(n_boot, n - 1))
    Us = np.empty((n_boot, n, r))
    Us[:, 0] = U[0]
    for t in range(1, n):
        Us[:, t] = fit["c"] + Us[:, t - 1] @ fit["F"].T + E[idx[:, t - 1]]
    X = np.concatenate([np.ones((n_boot, n - 1, 1)), Us[:, :-1]], axis=2)
    Y = Us[:, 1:]
    A = np.linalg.solve(np.einsum("bti,btj->bij", X, X), np.einsum("bti,btj->bij", X, Y))
    c, F = A[:, 0], np.transpose(A[:, 1:], (0, 2, 1))
    ok = np.max(np.abs(np.linalg.eigvals(F)), axis=1) < 1
    return c[ok], F[ok]


def a_draws(c: np.ndarray, F: np.ndarray, u_t: np.ndarray, T: int) -> np.ndarray:
    """Expected fall a*_b = u_t - m_T under each bootstrap draw."""
    r = len(u_t)
    mu = np.linalg.solve(np.eye(r)[None] - F, c[..., None])[..., 0]
    FT = np.linalg.matrix_power(F, T)
    return u_t - (mu + np.einsum("bij,bj->bi", FT, u_t - mu))


def spectral(M: np.ndarray, V: np.ndarray) -> dict:
    """Generalised eigenvalues of (M, V) and Gonzalo's two diagnostics."""
    lam = eigh(M, V, eigvals_only=True)
    lam = np.clip(lam, 1e-300, None)
    return {"ratio": float(np.sqrt(lam.max() / lam.min())), "width": float(np.sqrt(lam.max()) - np.sqrt(lam.min())),
            "lam_min": float(lam.min()), "lam_max": float(lam.max())}


def ranking_change(a, V, M, B, c_half, grid, rhos=(0.5, 1.0, 2.0)) -> dict:
    """Does the robust choice differ from the nominal one? And does Proposition 3 hold?

    A change is 'material' if the chosen directions differ by more than 1 degree.
    Prop 3: a reversal needs Z0(h_nom) - Z0(h_rob) <= rho * (sqrt(lmax) - sqrt(lmin)).
    """
    z0 = scores(grid, a, V, B, c_half)
    i0 = int(np.argmax(z0))
    sp = spectral(M, V)
    out = {}
    for rho in rhos:
        zr = scores(grid, a, V, B, c_half, M, rho)
        ir = int(np.argmax(zr))
        cosang = np.clip(grid[i0] @ grid[ir] / (np.linalg.norm(grid[i0]) * np.linalg.norm(grid[ir])), -1, 1)
        out[f"change_{rho:g}"] = bool(np.degrees(np.arccos(cosang)) > 1.0)
        out[f"prop3_ok_{rho:g}"] = bool(z0[i0] - z0[ir] <= rho * sp["width"] + 1e-9)
    return out
