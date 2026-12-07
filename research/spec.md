# Shared spec — notation, assumptions, Experiment A

**Purpose:** a single source of truth that Researcher A (theory, Gonzalo) and Researcher B (experiments, Fabio) agree on **before** working independently. Anything marked **[TO AGREE]** is a proposal from track B, not yet signed off.

Draft 1 — 13 Nov 2026.

---

## 1. Notation

| Symbol | Shape | Meaning |
|---|---|---|
| n | number | number of assets (Experiment A: n = 4, ordered A, B, C, D) |
| r | number | cointegration rank (Experiment A: r = 2) |
| P_t | n | vector of asset prices at day t (levels, not logs) |
| B | n × r | matrix whose columns are cointegrating vectors |
| U_t | r | stationary spreads, U_t = Bᵀ P_t |
| h | r | how much of each spread we hold |
| w | n | actual asset positions, w = B h |
| T | number | holding horizon in days |
| m_T | r | forecast mean of U_{t+T} given U_t |
| V_T | r × r | forecast covariance of U_{t+T} given U_t (market risk) |
| â | r | estimated expected spread decrease, â = U_t − m̂_T |
| M | r × r | covariance of the estimation error in â (estimation uncertainty) |
| C(w) | number | round-trip trading cost of positions w |
| ρ | number | size of the robust uncertainty set |

**Sign convention:** holding h means we are **short** the spread hᵀU, i.e. we profit when it falls.

$$\Pi_T = \mathbf{h}^\top(\mathbf{U}_t - \mathbf{U}_{t+T}) - C(B\mathbf{h})$$

$$Z_R(\mathbf{h}) = \frac{\mathbf{h}^\top\hat{\mathbf{a}} - C(B\mathbf{h}) - \rho\sqrt{\mathbf{h}^\top M\mathbf{h}}}{\sqrt{\mathbf{h}^\top V_T\mathbf{h}}}$$

## 2. Time is discrete (daily)

The course uses the continuous OU model dU = −K(U − μ)dt + Σ dW. Data come daily, so the code uses the **exact discrete version**, a VAR(1):

$$\mathbf{U}_{t+1} = \mathbf{c} + F\,\mathbf{U}_t + \boldsymbol{\varepsilon}_{t+1}, \qquad \boldsymbol{\varepsilon} \sim N(0, \Sigma_\varepsilon)$$

Dictionary between the two (Δ = 1 day):

| Continuous (theory) | Discrete (code) |
|---|---|
| e^{−KΔ} | F |
| μ | (I − F)⁻¹ c |
| m_T = μ + e^{−KT}(U_t − μ) | m_T = μ + F^T (U_t − μ) |
| V_T = ∫₀ᵀ e^{−Ks}ΣΣᵀe^{−Kᵀs} ds | V_T = Σ_{j=0}^{T−1} F^j Σ_ε (F^j)ᵀ |
| K | −log(F) (matrix logarithm) |
| stability: eigenvalues of K have positive real part | stability: eigenvalues of F have modulus < 1 |

Both columns give the same Gaussian forecasts at whole-day horizons. **[TO AGREE]** Theory results are stated with V_T and m_T only, so they hold in either column.

## 3. Experiment A — synthetic market (ground truth)

| Item | Value |
|---|---|
| Seed | 42 |
| Observations | 1,500 days |
| Split | first 1,000 train, last 500 test (chronological) |
| Common trends | X_t = X_{t−1} + 1.0·e_t, X_0 = 100; Y_t = Y_{t−1} + 0.8·e'_t, Y_0 = 50 |
| Stationary part | U_t = (Z_t, V_t), VAR(1) with c = 0 |
| Assets | A = X, B = Y, C = X + Y + Z, D = 2X − Y + V |

True dynamics of the spreads:

| F | Z yesterday | V yesterday |
|---|---|---|
| **Z today** | 0.90 | 0.05 |
| **V today** | 0.02 | 0.85 |

| Σ_ε | Z | V |
|---|---|---|
| **Z** | 0.36 | 0.144 |
| **V** | 0.144 | 0.64 |

(shock sd 0.6 for Z, 0.8 for V, correlation 0.3). Eigenvalues of F ≈ 0.915 and 0.835, i.e. half-lives ≈ 7.8 and 3.8 days. U_0 is drawn from the stationary distribution, so there's no burn-in artefact.

True cointegrating vectors (rows A, B, C, D):

| | b₁ (C − A − B = Z) | b₂ (D − 2A + B = V) |
|---|---|---|
| A | −1 | −2 |
| B | −1 | +1 |
| C | +1 | 0 |
| D | 0 | +1 |

Checks built into the design:
- **No pair is cointegrated.** No non-zero mix a·b₁ + b·b₂ has only two non-zero entries.
- **Every triple is cointegrated**, e.g. 3B − 2C + D = V − 2Z and −3A + C + D = Z + V.
- Only B's column space is identified. Estimates are compared after normalising so that the C and D rows form the identity (which is how the true B above is written), and also by principal angles between subspaces.

**Rule:** the estimator never sees TRUE_B, X, Y, Z or V. It only sees prices.

## 3b. Experiment B — markets where M is not proportional to V

Motivation: in the Experiment A market M ≈ 0.11·V, so by Result 1 robustness cannot re-rank baskets. To test whether robustness improves **selection**, one spread is made slow (its expected move is hard to estimate) and the other fast:

| Scenario | F | True half-lives (days) | √(max/min eig of V^-1/2 M V^-1/2) |
|---|---|---|---|
| homogeneous | [[0.90, 0.05], [0.02, 0.85]] | 7.8 / 3.8 | 1.21 |
| slow | [[0.98, 0.05], [0.02, 0.80]] | 47 / 3.0 | 1.77 |
| very slow | [[0.99, 0.03], [0.01, 0.80]] | 82 / 3.1 | 3.03 |

(1.0 = exactly proportional; medians over 15 seeds at the first test day.)

Other changes vs Experiment A: X₀ = 300, Y₀ = 200 so that prices stay positive and returns on gross notional are well defined. The engine trades the best basket **every** test day (no entry threshold), so arms differ only in which basket they pick. Arms: oracle (true B, F, Σ; M = 0) and walk-forward with ρ ∈ {0, 0.5, 1, 2}. Significance comes from seed-level paired differences vs ρ = 0.

## 3c. Results 3 and 4 — marginal asset inclusion

**What "leaving asset j out" means here.** With r = 2 and n = 4, the condition w_j = (Bh)_j = 0 is one linear equation in h, so for each asset there is exactly one basket direction (up to sign) that doesn't hold it:

| Asset left out | h (true B) | w = Bh (A, B, C, D) |
|---|---|---|
| A | (2, −1) | (0, −3, 2, −1) |
| B | (1, 1) | (−3, 0, 1, 1) |
| C | (0, 1) | (−2, 1, 0, 1) = spread V only |
| D | (1, 0) | (−1, −1, 1, 0) = spread Z only |

These 2n directions are exactly where the cost C(Bh) has a kink.

**Result 3 (local test).** h(u) = h₀ + u d with (Bh₀)_j = 0, d ⟂ h₀, scaled so that (Bd)_j = ±1, and h₀ scaled so that Σ|w| = 1. The one-sided derivative at u = 0⁺ splits into four pieces, all divided by S = √(h₀ᵀVh₀):

| Piece | Formula |
|---|---|
| incremental profit | dᵀa / S |
| incremental cost | −C′(Bh₀; Bd) / S, where C′ charges 2c·sign(wᵢ)δᵢ on held assets and 2c·\|δ_j\| on the new one |
| estimation uncertainty | −ρ (dᵀMh₀) / √(h₀ᵀMh₀) / S |
| covariance risk | −N (dᵀVh₀) / S³, with N = numerator of Z_R at h₀ |

Because of the kink, the long and short derivatives sum to −4c\|δ_j\|/S < 0, so both can be negative. In that case leaving j out is a local optimum.

**Result 4.** max over all h ≥ max over h with w_j = 0. Experiment: Experiment B markets, 300 seeds each. Every strategy trades every test day, with all four assets or with asset j forbidden. Arms: oracle and walk-forward with ρ ∈ {0, 2}. Comparisons are paired by seed. The full search uses the 360-angle grid plus the 8 exact kink directions.

## 3d. Experiment C — four-strategy backtest

Strategies A (pairs z-score), B (Johansen basket z-score), C (probability, Φ(Z) ≥ 0.6, hold T = 10), D (robust, ρ = 0.5 headline fixed in advance; 1 and 2 sensitivity). Shared rules: walk-forward refit every 50 days, unit gross capital per position, c = 0.02 per unit, daily P&L, flat at the end. z-score bands: enter at |z| > 2, exit inside ±0.5. Markets: homogeneous, slow, very slow, plus a regime break (homogeneous → very slow at day 1250). Seeds 1001–1300 per market. `MarketParams` gained optional `F_after`/`break_at`; the defaults reproduce every earlier experiment.

## 4. Open items [TO AGREE]

1. **Cost model.** Proposal: C(w) = 2 Σᵢ cᵢ |wᵢ| (half-spread cᵢ per unit, paid on entry and exit), cᵢ = 0.02 for all assets to start. Charged on w = Bh, never on h.
2. **Normalisation for comparing baskets.** Proposal: gross notional Σᵢ |wᵢ| Pᵢ,t = 1 at the decision time.
3. **Estimating M.** Proposal: residual bootstrap on the training window. Resample VAR residuals, rebuild U paths, refit (c, F), recompute â at the decision point; M = covariance of those â across ≈ 500 refits.
4. **Horizon.** Proposal: T = 5 days for the headline result, with sensitivity over T ∈ {1, 2, 5, 10, 20}.
5. **Does B̂ get re-estimated in the backtest?** Proposal: walk-forward, refit every 50 days on an expanding window.
