# Pilot 2 — which markets can this strategy work in? (pre-registered)

**Locked 14 Nov 2026, before any Pilot 2 data was downloaded.** Checksum: [pilot2_plan.sha256](pilot2_plan.sha256).

## 1. Why

Pilot 1 (claim P1) found no edge on 3 ETF groups. Diagnostic: the typical 10-day gross gain (2–10 bp) was below the round-trip cost (10 bp), and the model was overconfident even before costs. Fabio's hypothesis: *the markets were not related enough*. This study searches for the conditions under which the strategy works, **without fooling ourselves**.

## 2. The honesty design: three periods

| Period | Dates | Use |
|---|---|---|
| Development | up to 31 Dec 2022 | Anything goes: explore, compare markets, tune the rule |
| **Freeze** | — | The final rule is written to `research/pilot2_rule.json` and checksummed |
| **Holdout** | 3 Jan 2023 – 13 Nov 2026 | The frozen rule is run **once**. No changes afterwards |

The development code physically cuts the data at 31 Dec 2022. Holdout prices are downloaded in the same file but not read, plotted or summarised until the rule is frozen.

Inside development, a rule is fitted on test days up to 2018 and checked on 2019–2022 before it is frozen, to limit over-fitting.

## 3. Universe (fixed now)

About 60 groups of 4 assets, listed in `src/pilot2.py` (`UNIVERSE`), chosen to span very different markets:
- **Volatile, linked stocks:** gold and silver miners, oil producers and services, tankers, steel, airlines, banks, semiconductors, Brazilian ADRs and others.
- **Calm, linked stocks:** utilities, staples, pharma, railroads, Canadian banks, apartment REITs.
- **ETFs:** sectors, countries, metals, bonds, currencies, and near-duplicates (index trackers) as a "too related" control.
- **Crypto:** 3 groups of large coins (data from Nov 2017; costs 10 bp per side instead of 5).

All 12 Pilot 1 groups are included. A group is dropped only for missing data (> 1% of days), never for results.

## 4. Selection is walk-forward

There is no one-off screening. At every refit (50 days, rolling 1,000-day window) each group is re-tested, and it is traded in the next block only if it passes the frozen rule **using the trailing window alone**. A group can come and go.

## 5. What may be tuned on development data

| Knob | Values allowed |
|---|---|
| Horizon T | 5, 10, 20 days |
| Robustness ρ | 0, 0.5, 1, 2 |
| Entry probability | 0.6, 0.7, 0.8, 0.9 |
| Margin of safety: predicted gross edge ÷ round-trip cost | no minimum, 2, 3, 5 |
| Block filters (trailing data only) | cointegration strength, half-life, spread volatility, the group's own past hit rate |
| Asset class | may be restricted, if development data justify it |

The core method stays the same: Johansen spreads, VAR(1) forecast, Z_R score, bootstrap M.

## 6. Questions answered on development data

1. Which asset classes show a net edge, for each strategy (A pairs, B basket z, C/D probability)?
2. Does **stronger cointegration** ("more related") predict a larger net edge? (Fabio's hypothesis.)
3. Does **predicted edge ÷ cost** predict it? (The Pilot 1 diagnostic.)
4. Where is the probability honest?

## 7. Holdout verdict (fixed now)

Portfolio = equal capital in every universe group with valid data; idle capital earns 0. Crypto weekend returns are added to the next business day.

- **"Works"**: holdout net Sharpe > 0 with Newey–West t > 2 (10 lags).
- **"Promising, not proven"**: Sharpe > 0.5 but t ≤ 2.
- **"Does not work"**: otherwise.

Also reported whatever happens: A and B baselines on the same universe, calibration (predicted vs realised wins), number of trades, the result by asset class, and the development-period numbers next to the holdout ones.

## 8. Known weaknesses (stated in advance)

- **Survivorship:** the universe is made of assets still listed in 2026.
- **Hindsight in the universe:** it was chosen in 2026 by someone who knows roughly what happened in 2023–2026. The mechanical walk-forward selection limits this but can't remove it.
- **Mild contamination:** Pilot 1 showed 2019–2024 results for 3 groups (all poor).
- **Costs:** 5 bp per side for stocks and ETFs, 10 bp for crypto, no borrow fees, no market impact, trading at the close. Illiquid names (tankers, silver miners) would really cost more.
- **One holdout:** 3.9 years. A true Sharpe of 1 gives an expected t of about 2, so a real but modest edge can still fail the test.

## 9. Deviations

*(format: date · what changed · why)*

**D1 · 14 Nov 2026 · crypto excluded, wider universe, a 1 bp cost scenario. Decided on development data only, before any holdout result existed.**

*What development data showed* (files `results/pilot2_dev_*.txt`):
1. No single rule, market or filter works on its own. A group's Sharpe in 2014–18 does not predict its Sharpe in 2019–22 (correlation +0.01 to +0.11). Stronger, confirmed or longer-lived cointegration does **not** help (confirmed relationships win only 20–29% of trades).
2. Only 3–12% of the predicted move is realised. The model is overconfident everywhere.
3. Crypto is negative in every arm and so volatile that it swamps an equal-capital portfolio.
4. Without crypto there is a small, broad edge: 92% of the 48 grid rules are positive in both halves at 5 bp (mean Sharpe 0.37), and all 24 at 1 bp (mean 0.57).
5. The edge comes from **breadth**: one group has Sharpe 0.05 (5 bp) or 0.14 (1 bp), groups are uncorrelated (+0.002), and 57 groups reach 0.54 / 0.73.
6. Averaging over the robust rules (ρ = 0.5 and 1) beats averaging over the nominal ones (ρ = 0): 0.54 vs 0.36 at 5 bp, with about a third of the drawdown.
7. Sizing trades by predicted risk does not help at 5 bp. Not used.

*What changes:*
- **Crypto is excluded** (allowed by §5).
- **106 more groups** are added for breadth: `src/pilot2_universe2.py`, fixed before their data was downloaded. None was looked at before the freeze.
- **The frozen strategy** is `research/pilot2_rule.json`: the average of 16 robust rules (T = 5, 10; ρ = 0.5, 1; entry probability 0.6–0.9), equal capital per group.
- **Primary test stays at 5 bp per side** with the §7 verdict. A **1 bp scenario** is added as a secondary test, because 5 bp is far above the real cost of the most liquid ETFs and large stocks. It is not a result for someone paying retail spreads on small stocks.
- Settings outside the §5 table that were looked at on development data (entry probabilities 0.95 and 0.975; costs of 0 and 1 bp) are reported, and only the 1 bp scenario is carried forward.

*Expected holdout result, written down in advance:* development Sharpe is about 0.5 (5 bp) and 0.7 (1 bp) on 57 groups. Even if that is real, 3.9 years give an expected t of about 1.0 to 1.4, so "promising, not proven" is the most likely verdict; more groups may raise it.
