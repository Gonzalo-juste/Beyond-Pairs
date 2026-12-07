# Pilot — implementation rules (decided before the download)

These rules fill gaps the plan doesn't cover. They were written and locked **before any real data was downloaded**, alongside `src/pilot.py`. Checksums: [pilot_plan.sha256](pilot_plan.sha256).

1. **Date alignment:** keep the dates on which all 4 tickers have a price (inner join). "Missing share" = 1 − (common days ÷ days on which any of the 4 has a price).
2. **Singular normalisation:** if the last r rows of the Johansen vectors can't be inverted, that block is treated as rank 0 (no new trades).
3. **Unstable VAR:** if the fitted VAR(1) on the spreads is not stable (an eigenvalue of F with modulus ≥ 1), strategies C and D open no new trades in that block. A trade that is already open runs to its normal close.
4. **Rank changes (B):** if the number of spreads changes at a refit, open basket positions are closed.
5. **Bootstrap draws (D)** are normalised on the same rows as the estimate. If r = 1, M is a 1 × 1 matrix.
6. **One run:** the pilot is run once on the eligible groups. The result is reported as claim P1, whatever it shows.
