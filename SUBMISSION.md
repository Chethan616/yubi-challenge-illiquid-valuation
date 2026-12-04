**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** <FULL NAME>
**Institution & Roll Identifier:** <COLLEGE NAME> | <ROLL NUMBER>
**GitHub Repository Link:** https://github.com/Chethan616/yubi-challenge-illiquid-valuation
**Target Commit Hash:** <SHA>

## 1. Problem Definition
Most Indian corporate bonds rarely trade, yet NAVs and desks need a daily price per bond and an honest error bound. The engine must price stale and never-traded bonds, follow unseen market moves, resist manipulative prints, and keep its bounds valid through regime changes.

## 2. Solution Approach with use case
1. Ingest term sheets, ratings, prints and the G-sec zero curve. Bad rows are quarantined with a reason.
2. Convert every print to a Z-spread over that day's Nelson-Siegel-Svensson curve.
3. Fit on a training window, then for each print: **predict, score, update**.
4. Quote any bond, including an untraded private placement. The quote gives price, yield, spread, fair-value CI, trade-price PI, grade and a spread waterfall.

**Trade-offs**
* Transparent state-space model over black-box ML: every quote decomposes into auditable components.
* Conformal calibration over Gaussian error bars: the model gives the *shape* of uncertainty, conformal fixes its *scale*.

## 3. User Interface Design
A CLI summary, an interactive HTML report (calibration, rolling coverage, fan charts, valuation table) and a FastAPI service.

## 4. System Architecture & Technical Approach
`log(Z+25bp) = Surface(rating, tenor, sector, seniority, size) + a_g(t) + u_I(t) + v_j(t) + ε`
* **Surface:** Huber-IRLS ridge. Rating coefficients are isotonic (PAVA), so a downgrade never tightens the spread.
* **a_g:** rating-bucket random walks. Stale bonds reprice with the market through these.
* **u_I, v_j:** per-issuer Kalman filter over issuer and bond OU states. Sister bonds share information; with staleness, the basis decays toward comparables and variance rises.
* **ε:** variance `c0² + c1²/notional`. Innovations are clipped at 3.5σ (bounded influence).
* **Hyperparameters:** method of moments (same-day pairs, variograms): robust to fat tails, under 100 ms, versus ~1 s per MLE evaluation.
* **Calibration:** Mondrian Adaptive Conformal Inference (Gibbs & Candès 2021), one controller per staleness bucket, with scores scaled by a predictable EWMA of past errors.
* **Primitives:** shardable per-issuer state, sorted windows (O(1) quantiles), event log for replay.

## 5. Invariants, Concurrency & Edge Conditions
90 automated tests, including Hypothesis properties.
* **No look-ahead.** Corrupting future prints leaves the fit bit-identical, and replay at date d matches a fresh engine.
* **Event sourcing.** State depends on the set of prints, not their order. Late data replays deterministically and ingest is idempotent.
* **Calibration.** The ACI miscoverage bound holds on five adversarial sequences, and intervals are nested.
* **Monotonicity.** Price convex and decreasing in spread; spread monotone in rating; variance monotone in staleness.
* **Manipulation.** A print 5 points off-market moves the quote by less than ₹0.25.
* **Edge cases and concurrency.** Cold-start issuers, stubs, leap years, matured or unrated bonds, malformed CSVs. The API has a single writer behind a lock; quotes are read-only.

## 6. Empirical Benchmarks & Performance Metrics
Simulated market: 416 bonds, 120 issuers, 15.5k prints, 337 out-of-sample days, known ground truth. The simulator adds jumps, fat tails, migrations, an IL&FS-style default and a liquidity drought, none of which the model assumes.

| Metric | Ours | Gaussian | Matrix | Last trade |
|---|---|---|---|---|
| 90% PI coverage | 89.9% [89.2, 90.5] | 90.5% | – | – |
| Stress-window coverage | 89.9% | 83.6% | – | – |
| 5-seed coverage | 90.0 ± 0.1% | 88.8 ± 0.9% | – | – |
| Next-print MAE (bps) | **14.6** | – | 31.4 | 19.9 |
| Fair-value MAE (₹/100) | **0.58** | – | 1.42 | 1.04 |

Diebold-Mariano p < 1e-21; coverage CI by day-block bootstrap. Fit takes 0.5 s, ingest runs at ~6.8k prints/s, and a quote takes 0.34 ms at p50. Environment: Python 3.11, single core.

## 7. Trade-Off Analysis & Scalability Limits
* **Cross-covariance.** Dropping the factor-issuer cross-covariance trades a little accuracy for O(bonds per issuer) memory and sharding. Conformal absorbs the error.
* **Vol-scaled scores.** These raise worst-case stress coverage from 84.9% to 92.1% at an unchanged interval score.
* **10× bottlenecks.** The Python per-print loop (~150 µs) and the full replay on late data. Remedy: shard issuers across workers (factors as a small shared stream), port the filter to Rust or Numba, and checkpoint per issuer.
* **Model limits.** No embedded options and no floating coupons. The fair-value CI is model-based and slightly conservative (92.6% at a 90% target).

## 8. AI Assistance Audit Log
**Tools:** Claude Code (Anthropic Claude Opus) for code and tests. I reviewed every design choice and validated it by experiment.

1. **Flawed logic.** The AI's moment estimator subtracted the *total* residual variance as estimation noise for the factor volatility. That variance includes the persistent issuer premium, which cancels in weekly differences, so all volatilities collapsed to the 0.03 floor (truth ~0.10–0.19). Caught against simulator truth. Fixed by using only the non-persistent variance (0.12–0.24 recovered).
2. **Subtle bug.** When α_t ≥ 1 the AI's ACI returned a zero-width interval, where the guarantee's proof requires the empty set. It also fed back the *nested* thresholds instead of the raw ones. Fixed both; the adversarial tests now cover this.
3. **Bug.** `replay_until` copied a hand-picked attribute list and missed a cache; the no-look-ahead test caught it. More in `docs/AI_AUDIT_NOTES.md`.
