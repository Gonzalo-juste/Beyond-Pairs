"""Recover cointegration rank and vectors from prices alone (Johansen)."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.linalg import subspace_angles
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen, select_order


@dataclass
class JohansenResult:
    k_ar_diff: int  # lagged differences used (VAR lag p minus 1)
    rank_trace: int
    rank_maxeig: int
    trace_stats: np.ndarray
    trace_crit95: np.ndarray
    maxeig_stats: np.ndarray
    maxeig_crit95: np.ndarray
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray  # n x n, columns sorted by eigenvalue (strongest first)

    def beta(self, r: int | None = None) -> np.ndarray:
        """First r eigenvectors = estimated cointegrating vectors (n x r)."""
        r = self.rank_trace if r is None else r
        return self.eigenvectors[:, :r]


def choose_lag(prices: pd.DataFrame, maxlags: int = 10) -> int:
    """Number of lagged differences in the VECM, chosen by BIC."""
    sel = select_order(prices.values, maxlags=maxlags, deterministic="ci")
    return int(sel.bic)


def _sequential_rank(stats: np.ndarray, crit: np.ndarray) -> int:
    """Test r = 0, 1, ... and stop at the first one we can't reject."""
    for r, (s, c) in enumerate(zip(stats, crit)):
        if s < c:
            return r
    return len(stats)


def johansen(prices: pd.DataFrame, k_ar_diff: int | None = None, det_order: int = 0) -> JohansenResult:
    """Johansen trace and max-eigenvalue tests at the 5% level.

    det_order = 0 allows a constant (so spreads may have a non-zero mean).
    """
    if k_ar_diff is None:
        k_ar_diff = choose_lag(prices)
    res = coint_johansen(prices.values, det_order, k_ar_diff)
    # cvt / cvm columns are the 90%, 95%, 99% critical values.
    return JohansenResult(
        k_ar_diff=k_ar_diff,
        rank_trace=_sequential_rank(res.lr1, res.cvt[:, 1]),
        rank_maxeig=_sequential_rank(res.lr2, res.cvm[:, 1]),
        trace_stats=res.lr1,
        trace_crit95=res.cvt[:, 1],
        maxeig_stats=res.lr2,
        maxeig_crit95=res.cvm[:, 1],
        # statsmodels solves a non-symmetric eigenproblem, so it can hand back
        # complex numbers with ~0 imaginary part; the true solution is real.
        eigenvalues=np.real(res.eig),
        eigenvectors=np.real(res.evec),
    )


def normalise_on_rows(beta: np.ndarray, rows: list[int]) -> np.ndarray:
    """Rotate beta (n x r) so that the chosen r rows become the identity.

    Only the column space of beta is identified; this picks one readable basis.
    For Experiment A use rows [2, 3] (assets C and D), matching TRUE_B.
    """
    return beta @ np.linalg.inv(beta[rows, :])


def estimate_B(prices, r: int = 2, rows: tuple[int, ...] = (2, 3), k_ar_diff: int = 0) -> np.ndarray:
    """Johansen vectors for a given rank, normalised on `rows` (Experiment A: C, D).

    k_ar_diff = 0 because BIC chose 0 in Experiment A; this keeps refits fast.
    """
    jo = johansen(pd.DataFrame(np.asarray(prices)), k_ar_diff=k_ar_diff)
    return normalise_on_rows(jo.beta(r), list(rows))


def subspace_angles_deg(b1: np.ndarray, b2: np.ndarray) -> np.ndarray:
    """Principal angles between two column spaces, in degrees (0 = identical)."""
    return np.degrees(subspace_angles(b1, b2))


def adf_pvalue(series: np.ndarray | pd.Series) -> float:
    """Augmented Dickey-Fuller p-value (small = stationary)."""
    return float(adfuller(np.asarray(series), autolag="AIC", result_object=False)[1])


def pairwise_engle_granger(prices: pd.DataFrame) -> pd.DataFrame:
    """Engle-Granger test for every pair: small p-value = the pair is cointegrated."""
    rows = []
    for a, b in combinations(prices.columns, 2):
        _, pval, _ = coint(prices[a], prices[b])
        rows.append({"pair": f"{a}-{b}", "p_value": pval})
    return pd.DataFrame(rows)
