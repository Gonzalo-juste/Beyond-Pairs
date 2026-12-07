# Frozen claims — Beyond Pairs

**Version 1.0 — frozen 14 Nov 2026** (planned window was 19–21 Nov, frozen early).
Track B (experiments, Fabio). Theory sign-off on Results 1–4 still needed from Gonzalo (track A); see §5.

## 0. Rules of the freeze

1. **Only the claims below go on the slides or into the talk.** Every number here comes from a file in `results/`, and the checksums in [results.sha256](results.sha256) lock those files. Check them with `shasum -a 256 -c research/results.sha256` from the project folder.
2. **Use the "Say" wording, never the "Don't say" wording.**
3. **No re-running to improve a number.** A change is allowed only to fix a bug or because a reviewer asks. It goes in §6 (amendments) with the date, the reason, and the old and new numbers.
4. **Every claim carries one qualifier**, said once at the start of the results and printed on the results slides: *"in simulated markets with a known structure (4 assets, 2 common trends, 2 stationary spreads)"*.
5. **Settings fixed in advance:** headline ρ = 0.5 (chosen in the probability-engine study, seeds 1–200, before Experiment C). Headline entry threshold P ≥ 0.6. The values ρ = 1, ρ = 2 and P ≥ 0.7 were listed before running as **sensitivity only**. Experiment C uses fresh seeds 1001–1300.

Status key: ✅ supported · 🟡 supported only under a stated condition · ❌ tested and **not** supported (we say so) · ⚠️ limitation

---

## 1. Claims at a glance

| ID | Claim (short) | Status | Slide |
|---|---|---|---|
| C1 | Pairs see nothing; Johansen recovers the 3-asset relationships from prices alone | ✅ | 1–2 |
| C2 | A tiny weight error lets the trend leak into the spread; walk-forward refitting fixes it | ✅ | 3 |
| C3 | The plain Gaussian P(profit) is overconfident; the robust version with ρ = 0.5 is honest | ✅ | 4 |
| C4 | Results 1 and 2 hold numerically: robustness can't re-rank when M ∝ V, and the switch happens exactly at ρ* | ✅ | 5 |
| C5 | Robust selection improves risk-adjusted return **when M is not ∝ V**, by lowering volatility | 🟡 | 5–6 |
| C6 | Result 3: the one-sided inclusion test is exact, and costs create "no-inclusion bands" | ✅ | 6 |
| C7 | Result 4: an optional asset can't hurt the oracle, can hurt the estimated nominal strategy, and robustness reverses the harm | ✅ | 6 |
| C8 | In a full backtest, baskets beat pairs by a wide margin | ✅ | 2 / 6 |
| N1 | Probability decisions beat a z-score basket on Sharpe | ❌ | 7 |
| L1 | Robustness protects against a regime change | ⚠️ (it doesn't) | 7 |
| L2 | Scope: simulated data, simplifications | ⚠️ | 7 |
| L3 | Novelty of the theory | ⚠️ (not established) | 7 |
| P1 | Real-ETF pilot (added 14 Nov, §6): no simulated advantage carries over; probabilities overconfident by ~47 pp | ⚠️ | 7 |
| P2 | 155-group search with a locked holdout (added 14 Nov, §6): no market works; a breadth edge in 2014–22 vanishes in 2023–26; robust loses least | ❌ | 7 |

---

## 2. Supported claims, with evidence

### C1 — Pairs miss it; Johansen finds it ✅
- **Say:** "In our market no pair of assets is cointegrated, yet two relationships exist across three or more assets, and Johansen recovers both from prices alone."
- **Evidence** (`experiment_a_summary.json`, seed 42):

| Check | Result |
|---|---|
| Engle–Granger p-values, all 6 pairs | 0.49 to 0.66 (none < 0.05) |
| Johansen rank (trace and max-eigenvalue) | 2 and 2 (truth: 2) |
| Angle between estimated and true space | 0.34° and 0.20° |
| Half-lives, estimated vs true (days) | 7.5 / 3.9 vs 7.8 / 3.8 |

- **Figure:** `experiment_a.png`
- **Don't say:** "pairs trading doesn't work" (only that it fails *here, by construction*).

### C2 — Stationary is not the same as safe: trend leakage ✅
- **Say:** "A weight error of 0.026 leaves a bit of the trend inside the spread. In a single run that roughly doubles the forecast calibration error; re-estimating every 50 days removes it."
- **Evidence** (`leakage_check_summary.json`, 500 seeds, T = 10):

| Arm | Typical calibration error, Z | Same, V | Runs with coverage < 90% |
|---|---|---|---|
| true weights (oracle) | 0.191 | 0.172 | 10% |
| weights fixed once | **0.397** | **0.355** | **30%** |
| walk-forward, refit every 50 days | 0.183 | 0.170 | 11% |

  The exact leakage formula predicts the errors: slope 1.00 (Z) and 1.02 (V), R² 0.75.
- **Figure:** `leakage_check.png`

### C3 — The plain probability is overconfident; ρ = 0.5 is honest ✅
- **Say:** "Treating estimated parameters as true makes the win probability too optimistic by 3 to 7 percentage points. Subtracting the estimation-uncertainty penalty with ρ = 0.5 brings predicted and realised win rates together, in two separate studies."
- **Evidence:**

| Study | Plain Φ(Z): predicted − realised | Robust ρ = 0.5: predicted − realised |
|---|---|---|
| Probability engine (200 markets, every day; `probability_engine_summary.csv`) | +5.7 pp (fixed weights), +3.0 pp (walk-forward) | **−0.1 pp** (best Brier score, 0.1675) |
| Experiment C, homogeneous (trade entries, fresh seeds) | +3.0 pp | **−0.0 pp** |
| Experiment C, slow | +6.3 pp | **+1.6 pp** |
| Experiment C, very slow | +6.8 pp | **+1.2 pp** |

- **Figure:** `probability_calibration.png`, or `experiment_c.png` panel (c)
- **Don't say:** "Φ(Z_R) is the true probability." It is a model probability that came out calibrated **in stable simulated markets**.

### C4 — Results 1 and 2 confirmed numerically ✅
- **Say:** "If estimation uncertainty is proportional to market risk, robustness only shifts every score by the same amount, so the ranking can't change. Otherwise the ranking of two baskets flips exactly at ρ* = (Z_A − Z_B)/(u_A − u_B)."
- **Evidence:**
  - Result 1: unit test; and in the homogeneous market M ≈ 0.11·V (proportionality ratio 1.21, where 1.00 = exact), so robust selection changes nothing: ΔSharpe −0.001 (`experiment_b_sharpe.csv`).
  - Result 2: unit test; and on a real day (`experiment_b_rho_star_demo.json`): Z₁ = 0.291, u₁ = 0.826; Z₂ = 0.061, u₂ = 0.229.

$$\rho^* = \frac{0.291 - 0.061}{0.826 - 0.229} = 0.385$$

  The two score lines cross at exactly 0.385.
- **Figure:** `experiment_b.png` panel (a)

### C5 — Robust selection helps when M is not ∝ V 🟡
- **Condition:** only when estimation uncertainty is **not** proportional to market risk (here: one spread slow and hard to estimate).
- **Say:** "When one relationship is much harder to estimate, robust selection raises risk-adjusted return. It does this by cutting volatility, not by raising average return."
- **Evidence A — selection only** (Experiment B, trade every day, 300 markets per scenario, per-trade Sharpe, `experiment_b_sharpe.csv`):

| Market (proportionality ratio) | ΔSharpe at ρ = 0.5 (t) | ΔSharpe at ρ = 2 (t) | Volatility change at ρ = 2 | Share of oracle gap closed at ρ = 2 |
|---|---|---|---|---|
| homogeneous (1.21) | 0.000 (0.5) | −0.001 (−2.0) | −1% | ≈ 0% |
| slow (1.77) | +0.022 (7.4) | +0.040 (9.8) | −13% | 36% |
| very slow (3.03) | +0.050 (11.1) | +0.084 (14.1) | −20% | 55% |

- **Evidence B — full backtest** (Experiment C, D − C, annualised Sharpe, 300 markets each, `experiment_c_comparisons.csv`):

| Market | Headline ρ = 0.5 (t) | Both at P ≥ 0.7 (t) | ρ = 2, sensitivity (t) |
|---|---|---|---|
| homogeneous | +0.10 (4.5) | +0.05 (2.4) | +0.25 (10.0) |
| slow | +0.12 (5.1) | +0.18 (7.5) | +0.43 (13.3) |
| very slow | +0.23 (7.9) | +0.22 (8.8) | +0.56 (17.2) |
| regime break | +0.07 (3.1) | +0.06 (2.7) | +0.20 (8.0) |

  In Experiment C robustness helps even in the homogeneous market, because there it also works as a stricter entry rule. The "both at P ≥ 0.7" column shows the gain survives when the entry rule is equalised.
- **Figures:** `experiment_b.png` panel (c), `experiment_c.png` panel (a)
- **Don't say:** "robustness increases returns" (mean return per trade falls slightly, by 0.2–0.4 bp in Experiment B). Don't say "ρ = 2 is optimal": it was a sensitivity value, and ρ was never tuned.

### C6 — Result 3: the marginal inclusion test ✅
- **Say:** "With 2 spreads and 4 assets, leaving one asset out picks a single basket. Trading costs put a kink there, so adding the asset long and adding it short can **both** lower the score. Then the 3-asset basket is the best choice."
- **Evidence:**
  - Analytic one-sided derivative = finite difference (20 random cases × both sides). The gap between the two sides is exactly −4c|δ_j|/S (`tests/test_inclusion.py`).
  - Best basket leaves an asset out on **15.5%** of days at c = 0.02 and **42.3%** at c = 0.06 (`inclusion_map_shares.csv`).
  - The local test agrees with global search on **97.0–99.8%** of days. On up to 2.9% of days a better basket exists elsewhere (the local-only limitation); up to 2.0% are grid resolution, falling to 0.04% with a finer grid.
  - Real day (Experiment A market, day 1000, ρ = 1, `inclusion_decomposition.csv`):

| Piece | Add A long | Add A short |
|---|---|---|
| incremental profit | +0.314 | −0.314 |
| incremental cost | −0.059 | −0.140 |
| estimation uncertainty | −0.082 | +0.082 |
| covariance risk | −0.183 | +0.183 |
| **total** | **−0.010** | **−0.189** |

- **Figure:** `inclusion.png` panels (a), (b), (e)
- **Don't say:** "the test finds the best universe": it is **local** only and ignores the fixed cost of a new instrument.

### C7 — Result 4: an optional asset helps the oracle but can hurt the estimate ✅ (central result)
- **Say:** "With true parameters, an extra asset can never lower the probability of profit, and in every case we tested it raised it. With estimated parameters the model always *believes* the extra asset helps, but it can hurt out of sample. Robust selection turns that loss into a gain."
- **Evidence** (`inclusion_summary.csv`, 300 markets per scenario):
  - Oracle win rate rises with the optional asset in **12 of 12** (market × asset) cases; the smallest gain is +3.1 pp (t = 21).
  - The key case, asset C in the very slow market (C only gives access to the slow, hard-to-estimate spread):

| Arm | Sharpe without C | Sharpe with C | Change (t) | Markets where C helps |
|---|---|---|---|---|
| oracle | 0.512 | 0.550 | +0.038 (9.9) | 71% |
| estimated, ρ = 0 | 0.454 | **0.397** | **−0.057 (−8.5)** | **34%** |
| estimated, ρ = 2 | 0.454 | 0.481 | +0.027 (5.6) | 66% |

- **Figure:** `inclusion.png` panels (f), (g)
- **Note:** this study used ρ ∈ {0, 2} (designed before the ρ = 0.5 headline was fixed for Experiment C). Report it as ρ = 2 and don't substitute other values.

### C8 — Baskets beat pairs in a full backtest ✅
- **Say:** "Trading the multi-asset relationships beats the best available pair in every market type, by more than 1.4 Sharpe."
- **Evidence** (Experiment C, B − A, annualised Sharpe):

| Market | Pairs | Basket | Difference (t) | Markets where basket is better |
|---|---|---|---|---|
| homogeneous | 0.22 | 2.88 | +2.66 (61) | 100% |
| slow | 0.16 | 1.96 | +1.80 (34) | 96% |
| very slow | 0.16 | 1.57 | +1.40 (24) | 92% |
| regime break | 0.20 | 2.06 | +1.86 (37) | 97% |

  The rolling-z pairs variant doesn't rescue pairs (B still +1.28 to +2.46).
- **Figure:** `experiment_c.png` panel (a)
- **Don't say:** "4× better than pairs" or similar ratios. Pairs' Sharpe is near zero, so ratios mislead.

---

## 3. Tested and not supported ❌

### N1 — "Probability decisions beat a simple basket rule"
- **Say:** "At our pre-set 60% threshold, choosing baskets by probability does **not** beat a z-score basket on Sharpe in general. It earns more in total but less smoothly. It wins when the spreads behave very differently, and it ties or wins at a pickier 70% threshold, which we had planned as a sensitivity check. Its real value is honest probabilities and being the base for the robust version."
- **Evidence** (C − B, annualised Sharpe):

| Market | At P ≥ 0.6, headline (t) | At P ≥ 0.7, sensitivity (t) |
|---|---|---|
| homogeneous | **−0.25 (−7.6)**, z-score wins | −0.06 (−1.8), tie |
| slow | −0.05 (−1.3), tie | +0.16 (4.0) |
| very slow | +0.15 (3.5) | +0.44 (10.4) |
| regime break | +0.06 (2.0) | +0.18 (5.4) |

  The z-score basket is invested 29–55% of the time and wins 81–92% of its trades. The probability strategy is invested ~97% of the time.
- **Don't say:** "our method beats z-score", or present 70% as the main setting.

---

## 4. Limitations to state ⚠️

### L1 — Robustness does not protect against a regime change
- **Say:** "When the market's dynamics change mid-test, every method earns less and every probability becomes overconfident. Our uncertainty term measures estimation noise in a fixed model; it can't detect that the model has changed."
- **Evidence** (Experiment C, regime break at day 1250):

| | Before break | After break |
|---|---|---|
| Average return per day, probability strategy | 1.00 bp | 0.62 bp (−38%) |
| Average return per day, z-score basket | 0.67 bp | 0.44 bp (−34%) |

| Strategy | Predicted − realised win rate |
|---|---|
| plain probability | +12.6 pp |
| robust ρ = 0.5 | +10.1 pp |
| robust ρ = 2 | +2.3 pp |

### L2 — Scope and simplifications
- Simulated data only. **The market was built with no cointegrated pairs, on purpose**, so it favours multi-asset methods over pairs.
- One unit of gross capital per position, no leverage, so absolute returns are small (~1–2.6% a year). Sharpe is the comparable number.
- Costs are a fixed half-spread of 0.02 per unit. There is no market impact, slippage, borrowing cost or fixed cost of adding an instrument.
- Trades happen at the same close as the signal (equally optimistic for every strategy).
- In Experiment B, 10-day trades are opened daily and overlap, so per-trade Sharpe values there **can't be annualised**. Comparisons are paired, so they remain fair. Experiment C uses daily, non-overlapping returns.
- No real-market test.

### L3 — Novelty
- Results 1, 2 and 4 are short, standard arguments (scaling, a linear crossing point, a larger feasible set). Result 3 is a one-sided directional derivative. The contribution is **putting them together into a tested criterion**, not new theorems.
- **Don't say:** "we prove a new theorem", "we invented robust stat-arb". The literature check is with Gonzalo.

---

## 5. Still to sign off

| Item | Who | Needed for |
|---|---|---|
| Proofs or derivations of Results 1–4, matching spec §3c (derivative formula, kink gap −4c\|δ_j\|/S) | Gonzalo | slides 5–6 |
| Literature overlap check for C6–C7 (Boyd et al. 2025; Zhao & Palomar 2018; Li & Papanicolaou 2022) | Gonzalo | slide 7, L3 wording |
| Spec §4 open items (cost model, normalisation, M via bootstrap, horizon, refit rule) | both | methods footnote |

## 6. Amendments

*(format: date · claim ID · reason · old number → new number)*

**16 Nov 2026 · C8 · rounding typo (bug fix, rule 3): pairs Sharpe in the regime-break market is 0.2048 in `experiment_c_summary.csv` · 0.21 → 0.20.** The difference B − A (+1.86, t 37) and every other number are unchanged; no result was re-run.

**14 Nov 2026 · new claim P1 (real-market pilot) · reported whatever it showed, as pre-registered · label: "deviates from plan (D1)".**

### P1 — On real ETFs the edge disappears and the probabilities are badly overconfident ⚠️

*Set-up:* [pilot_plan.md](pilot_plan.md), locked before any data. Yahoo adjusted closes 2015–2024. First 1,000 days for eligibility and first fit; test 21 Dec 2018 – 31 Dec 2024 (1,516 days, includes the 2020 crash). Rolling 1,000-day window, refit every 50 days, costs 5 bp per side. Run **once**.

*Eligibility (first 1,000 days only):* 3 of 12 groups had Johansen rank ≥ 1.
- **Passed:** US Treasury ETFs (trace 50.5 vs 47.9), Commodity-country ETFs (51.2), Corporate bond ETFs (131.1).
- **Failed:** Gold 44.7, Oil 38.5, Banks 40.5, Utilities 47.5, Railroads 44.1, Staples 42.5, Euro-area ETFs 34.7, Homebuilders 39.7, Pharma 37.8.
- The 4 planned backups ran out with 2 groups, so a second list (B5–B8) was added and locked before being checked (deviation D1).

*Results (annualised Sharpe in the test period):*

| Group | A pairs | B basket z | C prob | D robust 0.5 |
|---|---|---|---|---|
| US Treasury ETFs | 0.17 | −0.75 | −0.09 | −0.23 |
| Commodity-country ETFs | 0.59 | 0.39 | 0.14 | 0.18 |
| Corporate bond ETFs | 0.11 | 0.54 | 0.12 | −0.02 |
| Equal-weight (3 groups) | 0.58 | 0.41 | 0.14 | 0.13 |

| Comparison | EW ΔSharpe | HAC t | Same sign | Verdict |
|---|---|---|---|---|
| B − A (beyond pairs) | −0.17 | −1.0 | 2 of 3 | not established |
| C − B (probability) | −0.26 | −1.0 | 2 of 3 | not established |
| D − C (robustness) | −0.01 | −0.2 | 2 of 3 | not established |

*Calibration at trade entry (pooled):*
- C predicted 76% winners, got 29%: a **+47 pp** gap over 145 trades.
- D (ρ = 0.5) predicted 74%, got 26%: **+48 pp** over 81 trades.
- In simulation the gaps were +3 to +7 pp for C and about 0 for D.

*Exploratory, after the run (same trades, priced without costs):*
- Gross win rate was 48% / 41% / 60%. The average gross gain per trade was +2 / +10 / +5 bp, against a cost of 10 bp per round trip.
- So **costs swallow the edge**, and the model is overconfident **even before costs**.
- File: `results/pilot_diagnostic_exploratory.txt`.

*Say:* "On a small real-data pilot, none of the simulated advantages carried over. Even the simple strategies earn Sharpe ratios below 0.6, and the probability model, honest in simulation, predicted 75% winners and got under 30%. Real spreads move less, and less predictably, than the fitted model assumes, and 10 bp round-trip costs are larger than the typical 10-day move."

*Don't say:* "the method fails on real data" (3 groups, 6 years, none of the differences is significant); "pairs beat baskets on real data" (t = −1.0).

*Also worth saying:* 9 of 12 economically linked groups, including the textbook Gold, Oil and Banks examples, show no 4-asset cointegration in 2015–2018.

*Files:* `results/pilot.png`, `pilot_summary.csv`, `pilot_comparisons.csv`, `pilot_calibration.csv`, `pilot_blocks.csv`, `pilot_daily.csv`, `pilot_eligibility.json` (+ `_round1`), `pilot_log.txt`. Data checksum in `pilot_plan.sha256`.

*Effect on frozen claims:* none is changed. P1 adds a limit to C3 ("honest" applies to simulated markets only) and to C5/C8 ("simulated markets").

**14 Nov 2026 · new claim P2 (Pilot 2: which markets can work?) · reported whatever it showed, as pre-registered · label: "deviates from plan (D1)".**

### P2 — No market makes it work; breadth gives a small edge in 2014–2022 that vanishes in 2023–2026 ❌

*Set-up:* [pilot2_plan.md](pilot2_plan.md). Development on prices up to 31 Dec 2022; the strategy was then frozen ([pilot2_rule.json](pilot2_rule.json), checksummed) and run **once** on the holdout 3 Jan 2023 – 13 Nov 2026. Universe: 155 groups of 4 (110 stock groups, 30 equity-ETF, 8 bond-ETF, 7 metal, currency and commodity ETF groups).

*Development findings (60 groups, 2014–2022):*

| Question | Answer |
|---|---|
| Does "more related" help? | **No.** Trace strength above 2× the critical value: 38% winners. Relationships confirmed on unseen data: 20–29% winners. |
| Is any market reliably better? | **No.** A group's Sharpe in 2014–18 vs 2019–22: correlation +0.01 to +0.11. |
| How much of the predicted move arrives? | 3–12% (stocks: 144 bp predicted, 6 bp realised before costs). |
| Is it only costs? | No. Even at 0 bp most classes reach Sharpe 0.2–0.7. Bond ETFs flip from −0.27 (5 bp) to +0.67 (1 bp). |
| Crypto? | Negative in every arm. Excluded. |
| What does help? | **Breadth:** 1 group 0.05 → 57 groups 0.54 (5 bp); groups uncorrelated (+0.002). **Robustness:** robust ensemble 0.54 vs nominal 0.36. |

*Holdout result (frozen strategy = average of 16 robust rules, equal capital per group):*

| Costs per side | Development Sharpe (t) | **Holdout Sharpe (t)** | Verdict |
|---|---|---|---|
| 5 bp (primary) | 0.46 (1.5) | **−0.15 (−0.3)** | does not work |
| 1 bp (secondary) | 0.80 (2.6) | **+0.19 (+0.4)** | does not work |

| Holdout Sharpe (5 bp) | Robust ensemble | Nominal ensemble | B basket z | A pairs |
|---|---|---|---|---|
| All 155 groups | −0.15 | −0.57 | −0.80 | −1.08 (t −2.4) |
| Max drawdown, % of capital | 0.34 | 1.44 | 5.90 | 6.99 |

- Calibration in the holdout: predicted 77% winners, got 45% (**+31 pp**).
- Only 41% of groups had a positive holdout Sharpe. Breadth did not help: with no edge per group there is nothing to add up.
- The 98 groups added for breadth had a development Sharpe of 0.26 (5 bp), half that of the 57 the rule was designed on, which is a sign of over-fitting even inside development.
- About half of the development gain came in March–April 2020.

*Exploratory, after the run:* the robust ensemble lost significantly less than A pairs (t +2.5) and nearly so than B (t +1.9), but not significantly less than the nominal ensemble (t +1.3). It also has a third of the nominal volatility, so part of "losing less" is simply trading less.

*Say:* "We searched 155 groups across stocks, ETFs, bonds, metals, currencies and crypto with a locked development/holdout design. Stronger cointegration did not help. A small diversified edge appeared in 2014–2022, driven by breadth and largely by 2020, and it did not survive 2023–2026. The one result that held out of sample is relative: the robust version lost far less than pairs, baskets or the non-robust version."

*Don't say:* "the strategy works on real markets"; "robustness makes money" (its holdout Sharpe is negative); "the strategy is proven useless" (3.9 years; a true Sharpe of 0.5 would give a holdout this bad about one time in ten).

*Files:* `results/pilot2_final_report.txt`, `pilot2_final.png`, `pilot2_final_*.csv`, `pilot2_dev_*.txt` (all development analyses), `pilot2_final_posthoc.txt`. Checksums: `research/pilot2_plan.sha256`.

*Effect on frozen claims:* none is changed. P2 strengthens the limits already stated in P1 and L2, and gives C5 a real-data companion ("robust loses less", not "robust wins").

---

## Appendix — slide map (7 slides, 6–7 minutes)

| Slide | Message | Claims | Figure |
|---|---|---|---|
| 1 | Pairs miss relationships that exist across 3+ assets | C1 | Engle–Granger p-values (table) |
| 2 | A 3-asset example, recovered from prices alone; baskets beat pairs | C1, C8 | `experiment_a.png`; one number from C8 |
| 3 | Stationary ≠ profitable: trend leakage, costs, horizon | C2 | `leakage_check.png` |
| 4 | Probability of net profit, and is it honest? | C3 | `probability_calibration.png` |
| 5 | Robust criterion: when it re-ranks (ρ*) and when it can't (M ∝ V) | C4, C5 | `experiment_b.png` (a), (c) |
| 6 | Adding assets: local test, and why the oracle and the estimate disagree | C6, C7, C5 | `inclusion.png` (b), (g); `experiment_c.png` (a) |
| 7 | Conclusions and honest limits | N1, L1, L2, L3 | none or `experiment_c.png` (d) |
