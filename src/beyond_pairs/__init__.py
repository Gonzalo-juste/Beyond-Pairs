"""Beyond Pairs: robust profitability scoring and marginal asset admission for
multi-asset cointegrated statistical arbitrage.

Modules
-------
simulation      synthetic cointegrated markets with a known truth
cointegration   Johansen rank and basis, normalisation, Engle-Granger
forecasting     VAR(1) on the spreads: m_T, V_T, half-lives
costs           asset-level round-trip costs C(Bh)
probability     the scores Z and Z_rho, probability of profit, rho*
uncertainty     two-stage bootstrap for the estimation-uncertainty matrix M
inclusion       marginal asset inclusion (Result 3) and the optional-asset study (Result 4)
engine          walk-forward decision engine (simulated markets)
strategies      pairs, basket z-score, probability and robust strategies; accounting
pilot, pilot2   real-data studies P1 and P2
handoff         checks requested by the Track A note (rank gate, admission gate, M vs V)
"""

__version__ = "1.1.0"
