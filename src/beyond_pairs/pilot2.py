"""Pilot 2 (research/pilot2_plan.md): where can the strategy work?

Builds a "signal panel": for every group and every day, the best basket for each
horizon T and robustness rho, what the model predicted (edge, cost, risk, uncertainty,
probability) and what then happened over the next T days. Rules are then evaluated on
the panel, so tuning never needs a re-estimation.

Frozen modules and src/pilot.py are imported, not edited.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from beyond_pairs import uncertainty
from beyond_pairs.cointegration import johansen
from beyond_pairs.forecasting import fit_var1, forecast_cov, forecast_mean, half_lives
from beyond_pairs.inclusion import full_grid
from beyond_pairs.pilot import REFIT, WINDOW, _rows_for_bootstrap, account_prop, rank_and_B, unit_costs
from beyond_pairs.probability import best_direction

START, END, DEV_END = "2010-01-01", "2026-11-13", "2022-12-31"
CRYPTO_START = "2017-11-09"
TS, RHOS = (5, 10, 20), (0.0, 0.5, 1.0, 2.0)
N_BOOT = 100
BPS = {"crypto": 10.0}  # per side; every other class 5 bp
DEFAULT_BPS = 5.0

# name: (asset class, tickers).  Fixed before the download (plan section 3).
UNIVERSE = {
    # ---- volatile, linked stocks
    "Gold miners": ("stocks", ["NEM", "AEM", "KGC", "GFI"]),
    "Silver miners": ("stocks", ["PAAS", "HL", "CDE", "AG"]),
    "Oil majors": ("stocks", ["XOM", "CVX", "COP", "BP"]),
    "Oil producers": ("stocks", ["EOG", "OXY", "DVN", "APA"]),
    "Oil services": ("stocks", ["SLB", "HAL", "NOV", "RIG"]),
    "Natural gas": ("stocks", ["EQT", "RRC", "CTRA", "CNX"]),
    "Pipelines": ("stocks", ["EPD", "WMB", "OKE", "ENB"]),
    "Tankers": ("stocks", ["FRO", "TNK", "DHT", "NAT"]),
    "Steel": ("stocks", ["NUE", "STLD", "CLF", "CMC"]),
    "Diversified miners": ("stocks", ["FCX", "SCCO", "BHP", "RIO"]),
    "Brazil ADRs": ("stocks", ["VALE", "PBR", "ITUB", "BBD"]),
    "US banks": ("stocks", ["JPM", "BAC", "C", "WFC"]),
    "Regional banks": ("stocks", ["USB", "PNC", "FITB", "KEY"]),
    "Life insurers": ("stocks", ["MET", "PRU", "LNC", "PFG"]),
    "Asset managers": ("stocks", ["BLK", "TROW", "BEN", "IVZ"]),
    "Payments": ("stocks", ["V", "MA", "AXP", "COF"]),
    "Analog chips": ("stocks", ["TXN", "ADI", "MCHP", "INTC"]),
    "Chip equipment": ("stocks", ["AMAT", "LRCX", "KLAC", "ASML"]),
    "Big tech": ("stocks", ["AAPL", "MSFT", "GOOGL", "AMZN"]),
    "Airlines": ("stocks", ["DAL", "UAL", "LUV", "ALK"]),
    "Travel": ("stocks", ["CCL", "RCL", "MAR", "EXPE"]),
    "US homebuilders": ("stocks", ["DHI", "LEN", "PHM", "TOL"]),
    "Biotech": ("stocks", ["AMGN", "GILD", "BIIB", "REGN"]),
    # ---- calmer, linked stocks
    "Canadian banks": ("stocks", ["RY", "TD", "BMO", "BNS"]),
    "Railroads": ("stocks", ["UNP", "CSX", "NSC", "CNI"]),
    "Defense": ("stocks", ["LMT", "NOC", "GD", "RTX"]),
    "Big retail": ("stocks", ["WMT", "TGT", "COST", "KR"]),
    "Restaurants": ("stocks", ["MCD", "YUM", "SBUX", "DRI"]),
    "Consumer staples": ("stocks", ["KO", "PEP", "PG", "CL"]),
    "Alcohol": ("stocks", ["DEO", "BUD", "STZ", "TAP"]),
    "Big pharma": ("stocks", ["PFE", "MRK", "JNJ", "BMY"]),
    "Medical devices": ("stocks", ["MDT", "ABT", "SYK", "BSX"]),
    "Managed care": ("stocks", ["UNH", "CI", "HUM", "CNC"]),
    "US utilities": ("stocks", ["DUK", "SO", "AEP", "ED"]),
    "Telecom": ("stocks", ["T", "VZ", "BCE", "TU"]),
    "Apartment REITs": ("stocks", ["AVB", "EQR", "ESS", "UDR"]),
    # ---- equity ETFs
    "Energy ETFs": ("equity ETFs", ["XLE", "XOP", "OIH", "VDE"]),
    "Financial ETFs": ("equity ETFs", ["XLF", "KBE", "KRE", "VFH"]),
    "Chip ETFs": ("equity ETFs", ["SMH", "SOXX", "XSD", "PSI"]),
    "Clean energy ETFs": ("equity ETFs", ["TAN", "ICLN", "PBW", "QCLN"]),
    "Health ETFs": ("equity ETFs", ["IBB", "XBI", "PJP", "XLV"]),
    "Mining ETFs": ("equity ETFs", ["XME", "SLX", "XLB", "IYM"]),
    "Real estate ETFs": ("equity ETFs", ["VNQ", "IYR", "RWR", "ICF"]),
    "Tech ETFs": ("equity ETFs", ["QQQ", "XLK", "VGT", "IYW"]),
    "Index trackers": ("equity ETFs", ["SPY", "IVV", "VTI", "IWB"]),
    "US size ETFs": ("equity ETFs", ["DIA", "MDY", "IWM", "QQQ"]),
    "Cyclical sectors": ("equity ETFs", ["XLI", "XLB", "XLY", "XLK"]),
    "Defensive sectors": ("equity ETFs", ["XLP", "XLU", "XLV", "VNQ"]),
    "Commodity-country ETFs": ("equity ETFs", ["EWA", "EWC", "EWZ", "EZA"]),
    "Euro-area country ETFs": ("equity ETFs", ["EWG", "EWQ", "EWI", "EWP"]),
    "Asia country ETFs": ("equity ETFs", ["EWJ", "EWY", "EWT", "EWH"]),
    "Latin America ETFs": ("equity ETFs", ["EWZ", "EWW", "ECH", "ILF"]),
    "Broad international ETFs": ("equity ETFs", ["EEM", "VWO", "EFA", "VEA"]),
    # ---- metals, bonds, currencies
    "Gold": ("metal ETFs", ["GLD", "GDX", "SLV", "GDXJ"]),
    "Precious metals": ("metal ETFs", ["GLD", "SLV", "PPLT", "PALL"]),
    "US Treasury ETFs": ("bond ETFs", ["SHY", "IEI", "IEF", "TLT"]),
    "Corporate bond ETFs": ("bond ETFs", ["LQD", "VCIT", "VCSH", "VCLT"]),
    "Credit ETFs": ("bond ETFs", ["HYG", "JNK", "EMB", "PFF"]),
    "Currency ETFs": ("currency ETFs", ["FXE", "FXB", "FXF", "FXY"]),
    # ---- crypto (7-day calendar, data from Nov 2017)
    "Crypto majors": ("crypto", ["BTC-USD", "ETH-USD", "LTC-USD", "XRP-USD"]),
    "Crypto alts 1": ("crypto", ["BCH-USD", "ADA-USD", "XLM-USD", "TRX-USD"]),
    "Crypto alts 2": ("crypto", ["BNB-USD", "LINK-USD", "DOGE-USD", "ETC-USD"]),
}


def bps_for(asset_class: str) -> float:
    return BPS.get(asset_class, DEFAULT_BPS)


# --------------------------------------------------------------------------- signal panel
def signal_panel(P: np.ndarray, bps: float, start: int = WINDOW, window: int = WINDOW,
                 refit: int = REFIT, Ts=TS, rhos=RHOS, n_boot: int = N_BOOT, seed: int = 0):
    """Returns (signals, blocks). One signal row per (day, T, rho): prediction and outcome.

    Everything on a row with day t uses prices up to t only, except the columns
    `gross`, `cost_real` and `net`, which are the realised outcome over (t, t+T].
    All money columns are fractions of the 1 unit of gross capital in the position.
    """
    n, k = P.shape
    sig, blocks = [], []
    for s in range(start, n, refit):
        H = P[s - window : s]
        jo = johansen(pd.DataFrame(H), k_ar_diff=0)
        strength = float(jo.trace_stats[0] / jo.trace_crit95[0])
        r, B = rank_and_B(H)
        blk = {"block": s, "rank": r, "strength": strength, "status": "rank 0" if r == 0 else "ok"}
        if r == 0:
            blocks.append(blk)
            continue
        U = P @ B
        fit = fit_var1(U[s - window : s])
        if not fit.is_stable:
            blocks.append({**blk, "status": "unstable VAR"})
            continue
        with _rows_for_bootstrap(list(range(k - r, k))):
            ens = uncertainty.bootstrap_ensemble(H, B, 1, n_boot, np.random.default_rng([seed, s]))
        if len(ens.B) < 10:
            blocks.append({**blk, "status": "bootstrap failed"})
            continue
        grid = full_grid(B)[0] if r == 2 else np.array([[1.0], [-1.0]])
        hl = float(np.nanmax(half_lives(fit.F)))
        V = {T: forecast_cov(fit.F, fit.Sigma, T) for T in Ts}
        FT = {T: np.array([np.linalg.matrix_power(F, T) for F in ens.FT]) for T in Ts}
        blocks.append({**blk, "half_life": hl})
        for t in range(s, min(s + refit, n)):
            c = unit_costs(P[t], bps)
            ub = np.einsum("bnr,n->br", ens.B, P[t]) - ens.mu
            for T in Ts:
                if t + T > n - 1:
                    continue
                a = U[t] - forecast_mean(fit, U[t], T)
                M = np.atleast_2d(np.cov(ub - np.einsum("brs,bs->br", FT[T], ub), rowvar=False))
                for rho in rhos:
                    h, z = best_direction(a, V[T], B, c, M, rho, grid)
                    w = B @ h
                    g = float(np.sum(np.abs(w) * P[t]))
                    x = -w / g
                    risk = float(np.sqrt(h @ V[T] @ h))
                    edge = float(h @ a) / g
                    cost = 2.0 * float(np.sum(c * np.abs(w))) / g
                    gross = float(x @ (P[t + T] - P[t]))
                    cost_real = bps * 1e-4 * (1.0 + float(np.sum(np.abs(x) * P[t + T])))
                    sig.append((t, T, rho, s, r, strength, hl, z, (edge - cost) / (risk / g), edge, cost,
                                risk / g, float(np.sqrt(max(h @ M @ h, 0.0))) / g, gross, cost_real,
                                gross - cost_real, *x))
    cols = ["t", "T", "rho", "block", "rank", "strength", "half_life", "z", "z0", "edge", "cost", "risk",
            "unc", "gross", "cost_real", "net"] + [f"x{i}" for i in range(k)]
    return pd.DataFrame(sig, columns=cols), pd.DataFrame(blocks)


# --------------------------------------------------------------------------- rules on the panel
def apply_rule(sig: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Rows of the panel that the rule would accept as entries (before the 'already in a
    trade' logic). Rule keys: T, rho, p_enter, and optional min_ratio, min_strength,
    max_half_life, min_edge, max_edge."""
    from scipy.stats import norm

    d = sig[(sig["T"] == rule["T"]) & (sig["rho"] == rule["rho"])]
    ok = norm.cdf(d["z"]) >= rule["p_enter"]
    if rule.get("min_ratio"):
        ok &= d["edge"] >= rule["min_ratio"] * d["cost"]
    if rule.get("min_strength"):
        ok &= d["strength"] >= rule["min_strength"]
    if rule.get("max_half_life"):
        ok &= d["half_life"] <= rule["max_half_life"]
    if rule.get("min_edge"):
        ok &= d["edge"] >= rule["min_edge"]
    if rule.get("max_edge"):
        ok &= d["edge"] <= rule["max_edge"]
    return d[ok]


def trades_from_rule(sig: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Non-overlapping trades: enter on the first accepted day, hold T days, repeat."""
    cand = apply_rule(sig, rule).sort_values("t")
    keep, free_from = [], -1
    for row in cand.itertuples(index=False):
        if row.t >= free_from:
            keep.append(row)
            free_from = row.t + rule["T"]
    return pd.DataFrame(keep, columns=cand.columns)


def positions(trades: pd.DataFrame, n: int, k: int, T: int) -> np.ndarray:
    X = np.zeros((n, k))
    for row in trades.itertuples(index=False):
        X[row.t : row.t + T] = [getattr(row, f"x{i}") for i in range(k)]
    return X


def daily_returns(P: np.ndarray, trades: pd.DataFrame, T: int, bps: float, start: int = WINDOW) -> np.ndarray:
    """Daily net return (per unit of capital given to the group) from day `start` on."""
    X = positions(trades, len(P), P.shape[1], T)
    return account_prop(P, X, start, bps).ret.values
