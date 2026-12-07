# Real-market pilot — pre-registered plan

**Locked 14 Nov 2026, before any real price data was downloaded or looked at.**
Checksum: [pilot_plan.sha256](pilot_plan.sha256). Any later change goes in §8 with the date and reason, and the result must then be labelled "deviates from plan".

## 1. Question

Do the findings from simulated markets (C3 calibration, C5 robustness, C8 baskets vs pairs, N1) carry over to real US stocks and ETFs?

The pilot **cannot** test Results 1–4 directly: there is no "true" model or oracle in real data. Its outcome is reported as claim **P1** in `claims.md`, **whatever it shows**.

## 2. Universe (4 groups of 4 assets, linked by economics)

| # | Group | Tickers |
|---|---|---|
| 1 | Gold | GLD, GDX, SLV, GDXJ |
| 2 | Oil majors | XOM, CVX, COP, BP |
| 3 | US banks | JPM, BAC, C, WFC |
| 4 | US Treasury ETFs | SHY, IEI, IEF, TLT |

(BP replaces SHEL, decided before seeing data: SHEL's ticker history only begins in 2022.)

**Backup groups, used strictly in this order:**

| Order | Group | Tickers |
|---|---|---|
| B1 | Commodity-country ETFs | EWA, EWC, EWZ, EZA |
| B2 | US utilities | DUK, SO, AEP, ED |
| B3 | Railroads | UNP, CSX, NSC, CNI |
| B4 | Consumer staples | KO, PEP, PG, CL |

## 3. Eligibility rule (uses ONLY data before the test period)

A group is used only if **both** hold:
1. **Data:** all 4 tickers have daily prices for the whole period, with ≤ 1% of days missing after aligning dates (gaps are forward-filled).
2. **Cointegration:** on the first 1,000 trading days (the first training window, before any test day), the Johansen trace test (5%, constant, no lagged differences) finds rank ≥ 1.

A group that fails is **replaced by the next backup**, until 4 groups are eligible or the backups run out. Every group checked is reported, including the ones that failed and why.

**Forbidden:** replacing, adding or dropping a group because of its test-period results.

## 4. Data and timing

| Item | Choice |
|---|---|
| Source | Yahoo Finance daily prices via `yfinance`, adjusted for dividends and splits |
| Period | 2015-01-01 to 2024-12-31 |
| First training window | first 1,000 trading days (about 2015–2018) |
| Test period | every day after that (about 2019–2024, which includes the 2020 crash) |
| Re-estimation | every 50 trading days on a **rolling** window of the last 1,000 days |

## 5. Strategies (same as Experiment C, with the changes needed for real data)

| Strategy | Rule |
|---|---|
| A pairs | Smallest Engle–Granger p-value among the 6 pairs, OLS hedge ratio, enter at \|z\| > 2, exit inside ±0.5 |
| B basket z | Johansen spreads (rank chosen each refit), same z bands, weighted 1/sd |
| C prob | Best basket by Z; open if Φ(Z) ≥ 0.6; hold exactly T = 10 days |
| D robust | Same with Z_R, **ρ = 0.5**, bootstrap M (100 draws) |

Changes from the simulated setup, all decided here:
- **Rank chosen each refit** by the Johansen trace test (5%), capped at 2. Rank 0 means no new trades in that block. Spreads are normalised on the last r assets of the group.
- **Costs proportional to price:** 5 basis points of the price per unit per side, so c_i = 0.0005 × P_i. They are used both in the decision (cost term of Z) and in the P&L.
- Everything else as in Experiment C: decide and trade at the close, 1 unit of gross capital per position, daily P&L, flat at the end.

## 6. What is reported (all of it)

For every group: annualised Sharpe, annual return, volatility, max drawdown, number of trades, trade win rate, time in market, and the Johansen rank chosen at each refit. For C and D: predicted vs realised win rate at trade entry.

**Comparisons:** B − A, C − B, D − C, using daily return differences per group with a Newey–West t-statistic (10 lags), plus an equal-weight average over the 4 groups.

**Honest power warning:** 4 groups and about 6 years is a small sample. A difference is called "supported" only if t > 2 for the equal-weight average **and** it has the same sign in at least 3 of 4 groups; otherwise it is "not established".

## 7. Known weaknesses (stated in advance)

- Survivorship and selection bias: groups chosen in 2026 from well-known names and textbook pairs-trading examples.
- One data source, adjusted prices, no borrowing costs for short positions, no market impact.
- Small sample (see §6).

## 8. Deviations

*(format: date · what changed · why)*

**D1 · 14 Nov 2026 · second backup list, and the verdict rule for fewer than 4 groups.**

*What happened:* the eligibility check (first 1,000 days only, no test-period data looked at) passed only 2 of 8 groups: US Treasury ETFs (trace 50.5 vs 47.9) and Commodity-country ETFs (51.2 vs 47.9). Gold, Oil majors, US banks, Utilities (47.5), Railroads and Consumer staples have rank 0. Output kept in `results/pilot_eligibility_round1.json`. The backups ran out.

*What changes:* one extra backup list, written and locked **before any of these groups was checked**, used strictly in this order, with the same §3 rule:

| Order | Group | Tickers |
|---|---|---|
| B5 | Corporate bond ETFs | LQD, VCIT, VCSH, VCLT |
| B6 | Euro-area country ETFs | EWG, EWQ, EWI, EWP |
| B7 | US homebuilders | DHI, LEN, PHM, TOL |
| B8 | Big pharma | PFE, MRK, JNJ, BMY |

This is the **only** extension. If fewer than 4 groups qualify after B8, the pilot runs on the groups that qualified.

*Verdict rule for G groups:* "supported" needs equal-weight |t| > 2 **and** the same sign in at least ⌈0.75 × G⌉ groups (G = 4 → 3, as before; G = 3 → 3; G = 2 → 2).

*Why:* the user asked for the groups to be changed if they don't work; this does it using only pre-test data. *Cost of doing it:* screening 12 groups at 5% makes it likely that some qualifying group passed by chance (about 0.6 false passes expected if none were truly cointegrated). Result P1 is labelled **"deviates from plan (D1)"**.
