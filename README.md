# Beyond Pairs — research code

Built by **Fabio Pena Rodriguez** and **Gonzalo Juste**, EUTIC Quant Division.
Gonzalo led the theory (track A: the admission gate and its proofs); Fabio led the experiments and code (track B).

EUTIC Quant final project. Research question, notation and the open decisions are in [research/spec.md](research/spec.md).

> **Claims are frozen (v1.0, 14 Nov 2026):** see [research/claims.md](research/claims.md). Only those claims and that wording go on the slides. The checksums in `research/*.sha256` refer to the code as frozen, which is the git tag [`v1.0-frozen`](../../tree/v1.0-frozen) (files were later moved into `src/beyond_pairs/` without changing what they compute). They can only be checked on a machine that has the full `results/` tables, which are not in git.

## Setup

Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # exact versions + the beyond_pairs package (editable)
pytest -q
```

Code lives in the `beyond_pairs` package (`src/beyond_pairs/`), so scripts and notebooks use `from beyond_pairs.cointegration import johansen`.

Price data (`data/`) and the large result tables (`results/`) are not in git: the experiment scripts download and regenerate them. Figures in `results/` are kept.

## Run

```bash
.venv/bin/python -m pytest -q                      # unit tests
.venv/bin/python experiments/run_experiment_a.py   # Experiment A, phase 1
```

## Layout

| File | What it does |
|---|---|
| `src/beyond_pairs/simulation.py` | Synthetic market A = X, B = Y, C = X+Y+Z, D = 2X−Y+V (seed 42, rank 2) |
| `src/beyond_pairs/cointegration.py` | Johansen rank and vectors, normalisation, subspace angles, ADF, pairwise Engle–Granger |
| `src/beyond_pairs/forecasting.py` | VAR(1) on spreads, m_T, V_T, implied K, half-lives |
| `experiments/run_experiment_a.py` | Recovers the truth from prices alone and checks forecasts out of sample |
| `src/beyond_pairs/inclusion.py` | Leave-one-asset-out baskets, Result 3 one-sided derivative (4 pieces), exact-corner global search |
| `experiments/run_inclusion.py` | Marginal inclusion map + optional-asset study (Results 3–4) |
| `src/beyond_pairs/strategies.py` | Pairs z-score, basket z-score, probability and robust selection; common daily accounting and metrics |
| `experiments/run_experiment_c.py` | Four-strategy out-of-sample backtest, 4 markets × 300 seeds |
| `results/` | Plot and JSON summary |

## Experiment A, phase 1: results (13 Nov 2026)

- **Pairs miss it:** all 6 Engle–Granger p-values are between 0.49 and 0.66.
- **Johansen finds it:** trace and max-eigenvalue tests both give rank 2 (the truth). The vectors are within 0.34° of the true space; e.g. b₂ estimate (−2.026, +1.003, 0, 1) vs true (−2, 1, 0, 1).
- **VAR(1):** F̂ ≈ F to about 0.01; half-lives 7.5 / 3.9 days vs true 7.8 / 3.8.
- **Out of sample:** Z forecasts are well calibrated. V forecasts are biased (+0.36 sd at T = 5, +0.48 sd at T = 10). The cause is **trend leakage**: the 0.026 error in b₂ leaves −0.026·X inside the "stationary" spread. X fell about 16 points between train and test, which shifts V̂'s level by about +0.41.
  → Small errors in B̂ make the *spread itself* slightly non-stationary, so they bias â. This is part of the estimation uncertainty M, and a bootstrap of the VAR alone would miss it.

## Leakage check: 500 seeds (`experiments/check_leakage.py`)

T = 10. "Spread of z-mean" = how far off one run's calibration typically is (ideal ≈ 0, limited by sample noise).

| Arm | Z: spread of z-mean | V: spread of z-mean | Runs with coverage < 90% |
|---|---|---|---|
| oracle B (true vectors) | 0.191 | 0.172 | 10% |
| fixed estimated B | **0.397** | **0.355** | **30%** |
| walk-forward B (refit every 50 days) | 0.183 | 0.170 | 11% |

- On average across seeds the bias is ≈ 0, because the leaked trend is equally likely to go up or down. But in **a single run** the calibration error is about **twice** as large as an oracle's, and 30% of runs have 95% intervals that cover less than 90%.
- **The exact leakage formula explains it:** regressing observed on predicted z-mean gives slope 1.00 (Z) and 1.02 (V), intercept ≈ 0, R² 0.75. What remains after subtracting the prediction has the same spread as the oracle arm, i.e. it is pure sampling noise.
- **Seed 42 decomposed:** V's +0.48 = leakage +0.21 + ordinary bad luck +0.27 (the oracle arm itself shows +0.27 on this test window).
- **Walk-forward re-estimation removes the extra error** and brings calibration back to oracle level.

## Probability engine (`src/beyond_pairs/costs.py`, `src/beyond_pairs/probability.py`, `src/beyond_pairs/uncertainty.py`, `src/beyond_pairs/engine.py`)

- **Costs:** C(w) = 2 Σ 0.02·|wᵢ|, charged on w = B̂h.
- **Scores:** Z(h) and Z_R(h). Both are scale-free in h, so the best direction is found on a 360-angle grid (rank 2).
- **M:** a two-stage bootstrap. (1) Rebuild price histories from the error-correction model and re-run Johansen → B*. (2) Apply B* to the actual prices, fit a VAR, rebuild spread histories and refit → (μ*, F*). Then M_t = cov of â* on day t. The bootstrap's weight sd (≈ 0.03) matches the real weight error seen in Experiment A (0.026).
- **Tests** (`tests/test_probability.py`): the Day 5 worked example (P ≈ 70%), scale invariance, **Result 1** (M = cV ⇒ Z_R = Z − ρ√c and the same argmax), **Result 2** (the ranking flips exactly at ρ*), Φ(Z) vs a 200,000-path Monte Carlo (gap < 0.5 pp), and M being PSD.

Run: `.venv/bin/python experiments/run_probability_engine.py 200`

### Calibration study: 200 markets × 490 test days, T = 10

| Arm | Avg predicted P | Realised win | Gap | Brier | Trade if P ≥ 0.7: share / win / avg P&L |
|---|---|---|---|---|---|
| fixed B, ρ = 0 | 0.805 | 0.747 | **+5.7 pp** | 0.180 | 0.77 / 0.795 / 1.22 |
| walk-forward, ρ = 0 | 0.792 | 0.761 | +3.0 pp | 0.168 | 0.74 / 0.816 / 1.31 |
| walk-forward, ρ = 0.5 | 0.760 | 0.761 | **−0.1 pp** | **0.1675** | 0.66 / 0.832 / 1.39 |
| walk-forward, ρ = 1 | 0.725 | 0.761 | −3.6 pp | 0.170 | 0.57 / 0.849 / 1.47 |
| walk-forward, ρ = 2 | 0.650 | 0.761 | −11.1 pp | 0.184 | 0.41 / 0.876 / 1.62 |

Findings:
1. **The nominal Gaussian probability is overconfident**, because it treats the estimated parameters as true. With fixed B the 0.8–0.9 bin predicts 85% but wins 77.5%. Walk-forward halves the gap.
2. **ρ ≈ 0.5 gives honest probabilities** (best Brier score, and the calibration curve sits on the diagonal for P ≥ 0.6). ρ ≥ 1 is conservative, i.e. it behaves like a worst-case lower bound, as the theory intends.
3. **Robustness barely changes *which* basket is chosen here.** The realised win rate is 0.761 for every ρ, and the chosen h rotates by a median of only 1–2°. The reason is **Result 1 in action**: in this market M ≈ c·V, with c ≈ 0.11, and √(max/min eigenvalue of V^-1/2 M V^-1/2) ≈ 1.22 (1.0 = exactly proportional). So ρ mainly acts as a **stricter entry threshold**: fewer trades with a higher win rate and P&L per trade, but lower total P&L (share × avg: 0.97 at ρ = 0 vs 0.66 at ρ = 2).
4. **Implication for Experiment B:** to test whether robustness improves *selection*, we need markets where M is **not** proportional to V, e.g. one relationship estimated far less reliably (shorter history, a structural break, a noisier or more illiquid asset).

Worked decision (seed 42, day 1000): the best basket put ≈ 0 weight on A, i.e. a **3-asset basket** B, C, D (w = (0.003, 1.351, −0.899, 0.438)). This is a natural entry point for the marginal-inclusion question.

## Experiment B: when does robustness change the basket, and does it pay? (`experiments/run_experiment_b.py`)

Design in [research/spec.md §3b](research/spec.md): one spread slow (hard to estimate), the other fast, so that M is **not** ∝ V. 300 markets per scenario, best basket traded **every** day (so only the *choice* differs), T = 10, returns in bp of gross notional.

**Part 1 – Result 2 seen in data** (very slow market, seed 42, day 1001): basket 1 (A, B, C) has Z = 0.291, u = 0.826; basket 2 (A, B, D) has Z = 0.061, u = 0.229. The predicted switch is at ρ* = (0.291 − 0.061)/(0.826 − 0.229) = **0.385**, and the lines in panel (a) cross exactly there. Panel (b): the best direction rotates from 144° (ρ = 0) to 98° (ρ = 3), toward the reliably estimated spread.

**Part 2 – selection study** (seed-level paired tests vs ρ = 0; `results/experiment_b_sharpe.csv`):

| Scenario (M-vs-V ratio) | Arm | Mean ret (bp) | Return sd (bp) | Per-trade Sharpe | ΔSharpe vs ρ=0 (t-stat) | Seeds better | Oracle gap closed |
|---|---|---|---|---|---|---|---|
| homogeneous (1.21) | ρ = 0 | 9.32 | 13.3 | 0.701 | – | – | – |
| | ρ = 2 | 9.20 | 13.2 | 0.700 | −0.001 (−2.0) | 42% | ≈ 0% |
| | oracle | 9.67 | 13.1 | 0.739 | | | |
| slow (1.77) | ρ = 0 | 6.91 | 15.2 | 0.470 | – | – | – |
| | ρ = 1 | 6.62 | 13.3 | 0.501 | +0.031 (8.5) | 73% | 28% |
| | ρ = 2 | 6.51 | 12.9 | 0.510 | +0.040 (9.8) | 73% | 36% |
| | oracle | 7.37 | 12.7 | 0.581 | | | |
| very slow (3.03) | ρ = 0 | 6.47 | 17.5 | 0.397 | – | – | – |
| | ρ = 1 | 6.30 | 13.9 | 0.464 | +0.067 (12.4) | 80% | 44% |
| | ρ = 2 | 6.27 | 13.4 | 0.481 | +0.084 (14.1) | 82% | 55% |
| | oracle | 7.00 | 12.8 | 0.550 | | | |

Findings:
1. **Theory predicts where robustness matters, and the data agree.** When M ≈ cV (homogeneous) robust selection does nothing (Result 1). The further M is from proportional, the more it helps: ΔSharpe +0.04 (slow) and +0.08 (very slow).
2. **How it helps: less risk, not more return.** Mean return per trade falls slightly (−0.2 to −0.4 bp) but return volatility falls 13–20%, because the basket rotates away from the spread whose expected move is poorly estimated.
3. **Robustness recovers 36–55% of the gap** between the nominal estimate and the oracle (true parameters) in risk-adjusted terms.
4. Calibration: nominal overconfidence grows with heterogeneity (+3.1 → +5.9 → +6.8 pp); ρ = 0.5 is calibrated in all three scenarios (gap within ±1.1 pp).

Caveats: synthetic data; 10-day trades are opened daily, so they overlap (comparisons are paired, but per-trade Sharpe values can't be annualised); no position sizing or entry threshold; ρ was not tuned on test data (a fixed grid is reported).

## Results 3 and 4: marginal asset inclusion (`src/beyond_pairs/inclusion.py`, `experiments/run_inclusion.py`)

Run: `.venv/bin/python experiments/run_inclusion.py 300` (about 17 min). Design and formulas: [research/spec.md §3c](research/spec.md).

**Key fact:** with 4 assets and 2 spreads, "leave asset j out" (w_j = 0) is one equation, so for each asset there is exactly **one** basket direction that doesn't hold it. Those 8 directions (±) are where the cost has a kink, and the optimum often lands exactly on one of them.

**Tests** (`tests/test_inclusion.py`, 83 cases): the analytic one-sided derivative matches finite differences on 20 random cases × both sides; the kink gap is exactly −4c/S; Result 4 (full optimum ≥ every restricted optimum) holds on 30 random cases; the local test agrees with global search; corners appear with costs and never without them.

### Part 1: the marginal inclusion map (panels a–d)

| Market | Days where the best basket leaves one asset out |
|---|---|
| homogeneous, true parameters, c = 0.02 | 15.5% |
| same, costs ×3 (c = 0.06) | 42.3% |
| very slow, estimated, ρ = 0 | 15.4% |
| very slow, estimated, ρ = 1 | 0.6% (and 25.5% no-trade) |

- Each coloured ray is a "no-inclusion band": the cost kink makes both one-sided derivatives negative, so a 3-asset basket beats every 4-asset basket nearby. The bands **widen with costs**.
- Every corner in the maps is confirmed by the Result 3 test (both one-sided derivatives ≤ 0).
- Panel (e), on a real day (Experiment A market, day 1000, ρ = 1): adding A long gives profit +0.314, cost −0.059, uncertainty −0.082, risk −0.183, **total −0.010**. Adding A short gives a total of −0.189. Both are negative, so the best basket leaves A out. This matches the worked decision above (A weight 0.003).

### Part 2: does an optional asset help? (300 markets per scenario, paired by seed)

Forbidding A, B or D costs a lot in every market and arm (win rate −9 to −18 pp, all t > 17), because the only basket left mixes the spreads in a fixed ratio. The interesting case is **asset C**, whose only job is to give access to the **slow, hard-to-estimate** spread Z. Without C the strategy trades the fast spread V alone.

| Market | Arm | Win without C → with C | Sharpe without C → with C | ΔSharpe (t) | Seeds where C helps |
|---|---|---|---|---|---|
| homogeneous | oracle | 0.676 → 0.773 | 0.471 → 0.739 | +0.268 (65) | 100% |
| | ρ = 0 | 0.668 → 0.760 | 0.446 → 0.701 | +0.255 (62) | 100% |
| slow | oracle | 0.685 → 0.734 | 0.494 → 0.580 | +0.086 (21) | 89% |
| | ρ = 0 | 0.672 → 0.708 | 0.444 → 0.469 | +0.025 (4.4) | 60% |
| | ρ = 2 | 0.672 → 0.706 | 0.444 → 0.510 | +0.065 (12.5) | 80% |
| very slow | oracle | 0.691 → 0.723 | 0.512 → 0.550 | +0.038 (9.9) | 71% |
| | ρ = 0 | 0.676 → 0.692 | 0.454 → **0.397** | **−0.057 (−8.5)** | **34%** |
| | ρ = 2 | 0.676 → 0.694 | 0.454 → 0.481 | +0.027 (5.6) | 66% |

Findings:
1. **Result 4 holds for the oracle:** in all 12 (market × optional asset) cases the oracle's win rate rises with the extra asset (smallest gain +3.1 pp, t = 21). The win rate is the quantity the score targets.
2. **The estimated nominal strategy can be hurt:** in the very slow market, adding C **lowers** per-trade Sharpe from 0.454 to 0.397 (t = −8.5; worse in 66% of markets). The model always *believes* C helps (ex-ante Z rises every day by construction), but the extra spread it unlocks is the badly estimated one. This is the plan's "central distinction" in data.
3. **Robust selection turns the loss into a gain:** with ρ = 2 the same asset adds +0.027 Sharpe. Robustness makes it safe to widen the universe.
4. **Local vs global:** the Result 3 test (gain at the best restricted basket) agrees with the global search on 97.0–99.8% of days. Two kinds of disagreement: (i) up to 2.9% of days the local test says "don't add" but a different basket elsewhere is better (the local-only limitation the theory warns about); (ii) up to 2.0% the reverse, which is the 1° grid's resolution, since with a 16× finer grid it falls to 0.04% (checked on 5 seeds).

Caveats: synthetic data; the restricted universe with r = 2 is a single fixed basket, so A/B/D comparisons are lopsided; there is no fixed cost of adding an instrument; per-trade Sharpe values overlap (10-day trades opened daily) but comparisons are paired.

## Experiment C: the four-strategy backtest (`src/beyond_pairs/strategies.py`, `experiments/run_experiment_c.py`)

Run: `.venv/bin/python experiments/run_experiment_c.py 300 8` (300 markets per scenario, 8 processes, about 8 min). Redraw the figure only: `... run_experiment_c.py replot`.

| Strategy | Rule |
|---|---|
| A pairs | Pair with the smallest Engle–Granger p-value, OLS hedge ratio; enter at \|z\| > 2, exit inside ±0.5 (variant: rolling 60-day z) |
| B basket z | Johansen spreads, each traded with the same z bands, weighted 1/sd |
| C prob | Best basket by Z; open if Φ(Z) ≥ 0.6; hold exactly T = 10 days |
| D robust | Same with Z_R. **ρ = 0.5 is the headline, fixed in advance** (the calibrated value from the probability study); ρ = 1, 2 are sensitivity only |

Same rules for all: walk-forward refit every 50 days, decide and trade at the close, every position sized to 1 unit of gross capital, cost 0.02 per unit traded, daily P&L, flat at the end. Fresh seeds 1001–1300. A fourth market, **regime break**, is homogeneous until day 1250 (mid-test) and then switches to "very slow" dynamics. Tests (`tests/test_strategies.py`, 19): the daily P&L equals the sum of trades when c = 0, positions have unit gross at entry and are flat at the end, C/D trades match the model's P&L definition, and there is **no look-ahead** (changing prices after day 1180 leaves every earlier position unchanged).

**Annualised Sharpe** (mean of 300 markets; daily returns, no overlap):

| Market | A pairs | B basket z | C prob | D robust 0.5 | D robust 2 (sensitivity) |
|---|---|---|---|---|---|
| homogeneous | 0.22 | **2.88** | 2.63 | 2.73 | 2.88 |
| slow | 0.16 | 1.96 | 1.91 | 2.03 | 2.34 |
| very slow | 0.16 | 1.57 | 1.71 | 1.94 | 2.27 |
| regime break | 0.20 | 2.06 | 2.12 | 2.19 | 2.32 |

The plan's three questions (seed-paired ΔSharpe, t-stat, share of markets better):

| Question | homogeneous | slow | very slow | regime break |
|---|---|---|---|---|
| **B − A**: beyond pairs | +2.66 (t 61, 100%) | +1.80 (t 34, 96%) | +1.40 (t 24, 92%) | +1.86 (t 37, 97%) |
| **C − B**: probability decisions | **−0.25 (t −7.6, 32%)** | −0.05 (t −1.3, 46%) | +0.15 (t 3.5, 56%) | +0.06 (t 2.0, 52%) |
| **D − C**: robustness (ρ = 0.5) | +0.10 (t 4.5, 60%) | +0.12 (t 5.1, 60%) | +0.23 (t 7.9, 64%) | +0.07 (t 3.1, 58%) |
| D − C at ρ = 2 | +0.25 (t 10.0) | +0.43 (t 13.3) | +0.56 (t 17.2) | +0.20 (t 8.0) |
| D − C, both at p ≥ 0.7 | +0.05 (t 2.4) | +0.18 (t 7.5) | +0.22 (t 8.8) | +0.06 (t 2.7) |

Findings:
1. **Going beyond pairs is the big win.** No pair is cointegrated, so the pairs trader trades drifting spreads: Sharpe ≈ 0.2, median max drawdown ≈ 1.7% vs ≈ 0.3–0.8% for B. The rolling-z variant doesn't rescue it (0.29–0.42).
2. **Probability decisions do not beat a good z-score basket on Sharpe in general.** B wins in the homogeneous market (t −7.6), they tie in "slow", and C wins only when the spreads differ a lot ("very slow", t 3.5). C earns about 50% more return (≈ 2%/yr vs ≈ 1.4%/yr) because it is invested about 97% of the time against 29–55% for B, but with more volatility. This is an honest negative result: the value of C is in **honest probabilities** and in being the base for D, not in raw Sharpe.
3. **Robustness helps in every market**, at the pre-committed ρ = 0.5 (t 3.1–7.9) and more at ρ = 2. It isn't just a stricter entry rule: with both at p ≥ 0.7 robustness still adds +0.05 to +0.22. D at ρ = 0.5 beats B in very slow (+0.37, t 7.7) and regime break (+0.13, t 3.9), but not in homogeneous (−0.15, t −4.5).
4. **Calibration (trade entry):** in stable markets C is overconfident (+3.0 / +6.3 / +6.8 pp) and D at ρ = 0.5 is honest (−0.0 / +1.6 / +1.2 pp), which confirms the probability study on fresh seeds and a different trading rule.
5. **Regime break: robustness does not protect against a model change.** After day 1250 every strategy's average daily return falls by roughly 35–40% (C: 1.00 → 0.62 bp/day). All probabilities become overconfident (C +12.6 pp, D 0.5 +10.1 pp, D 2 +2.3 pp). M measures **estimation** noise in a fixed model; it can't see a structural change. This is a key limitation to state.

Caveats: synthetic data with a known linear structure (favours B, C, D over pairs by design, since there are no cointegrated pairs); all positions unlevered at 1 unit of gross capital, so absolute returns are small, and Sharpe is the comparable number; no fixed costs, slippage or market impact; trading at the signal's close is optimistic for every strategy equally.

## Real-market pilot (claim P1)

Pre-registered in [research/pilot_plan.md](research/pilot_plan.md) (plan and code locked by checksum before any download), run once. Steps: `run_pilot.py download`, then `eligibility`, then `run`.

- **Eligibility (first 1,000 days only):** 3 of 12 groups cointegrated: US Treasury ETFs, Commodity-country ETFs and Corporate bond ETFs. Gold, Oil, Banks and 6 others failed. The second backup list is deviation D1 (plan §8).
- **Test 2019–2024:**
  - Equal-weight Sharpe: A pairs 0.58, B basket 0.41, C prob 0.14, D robust 0.13.
  - No comparison is significant (|t| ≤ 1.0).
- **Calibration fails on real data:** C predicted 76% winners and got 29%; D predicted 74% and got 26%.
- **Exploratory:** the average gross 10-day gain (2–10 bp) is below the 10 bp round-trip cost, and gross win rates (41–60%) are still far below the prediction.

Figure: `results/pilot.png`. Full write-up: claims.md §6, P1.

## Pilot 2: which markets can work? (claim P2)

Plan: [research/pilot2_plan.md](research/pilot2_plan.md). Frozen strategy: [research/pilot2_rule.json](research/pilot2_rule.json). Development used prices up to 2022 only; the holdout (2023 – Nov 2026) was run once.

- **"More related" does not help.** Stronger, confirmed or longer-lived cointegration trades no better (confirmed: 20–29% winners).
- **No market is reliably better than another** (a group's Sharpe in one half of development does not predict the other half).
- **Breadth and robustness helped in development:** 1 group 0.05 → 57 groups 0.54; robust ensemble 0.54 vs nominal 0.36 (5 bp).
- **Holdout verdict: does not work.** Sharpe −0.15 (t −0.3) at 5 bp and +0.19 (t +0.4) at 1 bp on 155 groups.
- **What held out of sample:** the robust ensemble lost far less than the nominal one (−0.57), baskets (−0.80) and pairs (−1.08).

Steps: `run_pilot2.py download`, `run_pilot2.py dev`, `pilot2_dev.py describe|search`, `pilot2_dev_diag.py`, `pilot2_dev_confirm.py`, `pilot2_cost_build.py 0|1`, `pilot2_cost_analysis.py`, `pilot2_dev_nocrypto.py`, `pilot2_dev_design.py`, `pilot2_dev_breadth.py`, then `pilot2_final.py download2|build|report`. Figure: `results/pilot2_final.png`. Write-up: claims.md §6, P2.

## Track A handoff checks (16 Nov 2026)

Answers to section 11 of the Track A research note (Gonzalo Juste, 13 Nov 2026). Write-up: [docs/Track_B_response_to_Track_A.pdf](docs/Track_B_response_to_Track_A.pdf). Code: `src/beyond_pairs/handoff.py`, `experiments/run_handoff.py item1|item2|item3|item3b|item45|item5mc|item6|figures`, tests in `tests/test_handoff.py`. Outputs: `results/handoff/`.

- **Rank gate:** exact algebra confirms Proposition 1; Johansen gets the rank right in 84–89% of 300 markets.
- **Admission gate:** his Section 5 example is reproduced (crossings 0.6493506 / 0.7532468, Table 1 within 0.00004), and our Result 3 derivative equals his g − q.
- **C6 reconciled:** with z0 > 0 the local test never misses a better basket (Proposition 2); all earlier disagreements were z0 ≤ 0 days or grid resolution.
- **Null:** one-step OLS gives M = cV exactly, so robust selection changes nothing.
- **Our M ≠ cV comes from cointegration-vector uncertainty and the 10-day horizon** (very slow ratio 1.17 → 3.38). Unequal histories and heteroskedasticity also break it; the standard M cannot see a regime break.
- **Proposed claim changes (C6 wording, new G1/G2, L1 addition) await Gonzalo's agreement** and are not yet in claims.md.

## Next

1. ~~Freeze the claims~~ done 14 Nov: [research/claims.md](research/claims.md). ~~Real-data pilot~~ done 14 Nov (P1).
2. Send Gonzalo `research/claims.md` and spec §3c–3d: proofs of Results 1–4, the kink gap (−4c|δ_j|/S), and the literature check (claims.md §5).
3. Build the 7-slide deck from the slide map in claims.md (planned 22 Nov), then rehearse (23 Nov) and review (24 Nov).
