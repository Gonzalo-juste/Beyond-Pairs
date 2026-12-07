# Beyond Pairs: statistical arbitrage with baskets of cointegrated assets

Built by **Fabio Pena Rodriguez** and **Gonzalo Juste**, EUTIC Quant Division.

Pairs trading bets that two related prices move back together. We study the decision that comes before it: **when does adding another asset to a basket deserve capital**, once trading costs, future market risk and the risk that our own estimates are wrong are all priced in? We derive an exact admission rule, check it on simulated markets where the true answer is known, and test it once on a frozen holdout of 155 real asset groups (2023 to November 2026).

![Cumulative return of four strategies on 155 real asset groups, development period then frozen holdout](results/pilot2_final.png)

**Headline result.** On the holdout, no strategy was profitable after costs. The robust version lost least: a Sharpe ratio of **−0.15 against −1.08** for pairs trading, and a maximum drawdown of **0.34% against 6.99%**. Part of that comes from trading less (about a tenth of the pairs strategy's volatility), and its edge over the same strategy *without* the robustness penalty is not statistically significant (t = +1.3). We report it as downside control, not as alpha.

## Key findings

| Question | Answer | Where |
|---|---|---|
| Can a basket capture a relationship no pair can? | Yes. In our simulated market every pair fails the cointegration test (p = 0.49 to 0.66), yet the Johansen test recovers both multi-asset relationships from prices alone. Baskets beat the best pair by **+1.40 to +2.66 Sharpe** across 4 market types (300 simulated markets each). | [log](docs/research_log.md#experiment-c-the-four-strategy-backtest-srcbeyond_pairsstrategiespy-experimentsrun_experiment_cpy) |
| Is the model's probability of profit honest? | The plain Gaussian probability is **3 to 7 points too optimistic** in simulation; subtracting an estimation-uncertainty penalty (ρ = 0.5, fixed in advance) brings it to **0.0 to 1.6 points**. On real data every version was overconfident by **31 to 48 points**. | [log](docs/research_log.md#calibration-study-200-markets--490-test-days-t--10) |
| When can that penalty change which basket we pick? | Only when estimation uncertainty is *not* proportional to market risk. With a one-step regression it is exactly proportional, and the choice never changes (0 of 9,000 days). Estimating the cointegrating weights and forecasting 10 days ahead break proportionality. Where they do, robust selection alone adds **+0.04 to +0.08** per-trade Sharpe, and nothing where they don't; in the full backtest, which also makes entry stricter, the robust strategy beats the plain one by **+0.07 to +0.23 Sharpe**. | [log](docs/research_log.md#track-a-handoff-checks-16-nov-2026) |
| Can an extra asset make things worse? | For a model that knows the true parameters, never. For an estimated one, yes: one extra asset cut the Sharpe ratio from **0.454 to 0.397**. The robust version turned the same asset into a gain (**0.481**). | [log](docs/research_log.md#results-3-and-4-marginal-asset-inclusion-srcbeyond_pairsinclusionpy-experimentsrun_inclusionpy) |
| Does the exact admission rule hold numerically? | Yes. The condition \|g(ρ)\| > q from the theory is reproduced to 10⁻⁷, and our independent derivative matches it to 10⁻¹². | [log](docs/research_log.md#track-a-handoff-checks-16-nov-2026) |
| Does it make money on real markets? | Not shown. See the headline result above. Stronger statistical relationships did not trade better, and the typical 10-day move (2 to 10 bp) was smaller than the 10 bp round-trip cost. | [log](docs/research_log.md#pilot-2-which-markets-can-work-claim-p2) |

## How we tried not to fool ourselves

- **Known truth first.** Every method is tested on simulated markets where the right answer is known, before it touches real prices.
- **Only the past.** All backtests are walk-forward: models are re-estimated every 50 days using data up to that day only, with tests that check no future price can change a past decision.
- **Settings fixed before testing.** The robustness level and entry threshold were chosen on one set of simulated markets and tested on fresh ones. The real-data plans were written and locked by checksum before any price was downloaded.
- **Frozen claims.** What we claim, and the exact wording, is fixed in [research/claims.md](research/claims.md). The code that produced it is preserved at the git tag [`v1.0-frozen`](https://github.com/Gonzalo-juste/Beyond-Pairs/tree/v1.0-frozen).
- **Negative results reported.** Including the two real-data studies, which did not find a profitable strategy.

## Reproduce

Python 3.11 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt   # exact versions + this package, editable
pytest -q                         # 151 tests, about 15 seconds
```

Then run any study, for example:

```bash
python experiments/run_experiment_a.py        # recover a known market from prices alone
python experiments/run_handoff.py item3       # the exact admission rule, reproduced
python experiments/run_experiment_c.py 300 8  # four-strategy backtest, 300 markets, 8 processes (~8 min)
```

The real-data studies download prices from Yahoo Finance (`experiments/run_pilot.py`, `experiments/run_pilot2.py`). Price data and large result tables are not stored in git; the scripts recreate them. Figures are kept in `results/`.

## Repository layout

| Path | What it holds |
|---|---|
| `src/beyond_pairs/` | The package: simulated markets, Johansen cointegration, VAR forecasts, the scores Z and Z_ρ, the bootstrap for estimation uncertainty, the admission test, strategies and the real-data pipelines |
| `tests/` | 151 tests, mostly against simulated markets with a known answer |
| `experiments/` | One script per study, figure or table |
| `research/` | Notation and design (`spec.md`), frozen claims (`claims.md`), pre-registered real-data plans and their checksums |
| `results/` | Figures |
| `docs/research_log.md` | Detailed notes and full tables from every study |

## Limitations

- The simulated markets have a known linear structure and no cointegrated pairs by design, which favours baskets over pairs.
- Costs are 5 basis points per side, with no borrowing costs or market impact.
- The real-data universe uses assets still listed in 2026 (survivorship bias), and its holdout has now been looked at: any new idea needs a fresh, untouched test.
- The exact admission rule is proved for going from one stationary direction to two, with proportional costs. Larger systems need more work.
- The estimation-uncertainty penalty cannot detect a regime change.

## Acknowledgements

Developed as the final project of the EUTIC Quant Division course *Beyond Pairs*. Course materials are not included in this repository.
