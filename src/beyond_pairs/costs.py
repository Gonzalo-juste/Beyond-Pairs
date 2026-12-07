"""Trading costs and exposure, always on the actual asset positions w = B h."""

from __future__ import annotations

import numpy as np

DEFAULT_HALF_SPREAD = 0.02  # price units per unit of asset, per side (spec 4.1, to agree)


def round_trip_cost(w: np.ndarray, c: float | np.ndarray = DEFAULT_HALF_SPREAD) -> np.ndarray:
    """C(w) = 2 * sum_i c_i |w_i|  (pay the half-spread on entry and on exit).

    Works on one position vector (n,) or a batch (k, n).
    """
    return 2.0 * np.sum(np.asarray(c) * np.abs(w), axis=-1)


def gross_notional(w: np.ndarray, prices: np.ndarray) -> np.ndarray:
    """sum_i |w_i| |P_i|: how much capital the basket ties up."""
    return np.sum(np.abs(w) * np.abs(prices), axis=-1)
