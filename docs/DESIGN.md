# Design notes

This is the long-form companion to `SUBMISSION.md`, which has an 800-word limit. It covers every modelling decision, why it was made, and what was rejected.

## 1. What "valuing an illiquid bond" means

Most Indian corporate bonds trade rarely. In the sample market the median bond prints 12 times in two years, and 17 of 416 never print. At any date we still need, for every bond:

1. a **point estimate** of its fair clean price;
2. a **fair-value interval**, the uncertainty about the latent price;
3. a **trade-price interval**, the range in which the *next* print should land.

Only (3) can be checked against reality, because fair value is never observed. So (3) carries the distribution-free guarantee. (2) is model-based and is validated only where ground truth exists, which means in simulation. The engine reports both and labels them separately.

## 2. Coordinates

Every print is converted to a **Z-spread** over the same day's fitted risk-free curve. That curve is Nelson-Siegel-Svensson, fitted to FBIL-style zero rates. The decay parameters are profiled on a grid and the betas come from ridge least squares, so the fit is deterministic with no local minima. The model works in the shifted log

    x = log(Z + 25bp)

for three reasons:

* spread changes are roughly proportional to spread level (AAA moves in single bps, BBB in tens), so a log makes the noise homoskedastic;
* the 25 bp shift admits slightly negative spreads on quasi-sovereign PSU paper;
* price is a strictly decreasing function of x, so **quantiles map exactly**. The 5% spread quantile is the 95% price quantile, with no delta-method approximation.

## 3. Model

    x_j(t) = S(rating, tenor, sector, seniority, size)   static surface
           + a_g(t)                                      market factor, rating group g (random walk)
           + u_I(t)                                      issuer premium (OU)
           + v_j(t)                                      bond basis (OU)
           + eps,     Var eps = c0^2 + c1^2 / notional   microstructure noise

**Static surface.** Huber-IRLS ridge regression. Weekly group fixed effects absorb market drift during training. The notch coefficients are isotonised with pool-adjacent-violators, so a downgrade can never tighten a spread. Sector and seniority effects are ridge-shrunk (partial pooling), which keeps a sector with three issuers from overfitting.

**Market factors.** Four random walks, one each for AAA, AA, A and BBB. Every print in a bucket updates its factor. This is how a stale bond reprices when the market moves.

**Issuer and bond states.** For each issuer there is a Kalman filter over `[u_I, v_1..v_k]`. A print on one bond updates its siblings through `u_I`. As the time since the last informative print grows, the OU dynamics pull the idiosyncratic mean back to the comparables-implied level, and the variance rises to its stationary value. That behaviour is what produces honest stale quotes.

**Joint update.** One scalar innovation updates both the factor and the issuer block. The factor-issuer cross-covariance this creates is then dropped. That keeps memory at O(bonds per issuer) instead of O(universe²), lets issuers be sharded independently, and the conformal layer corrects the small resulting mis-scaling.

**Bounded influence.** Innovations are winsorised at 3.5·sqrt(S). One print can move any state by at most `3.5 · gain · sqrt(S)`, and `test_single_print_influence_is_bounded` checks this exactly. Small tickets carry larger noise variance, so they have less influence. That is the defence against fat-finger prints and wash trades.

**Hyperparameters.** Method of moments, from training residuals only:

* noise: same-bond, same-day pairs, solved by non-negative least squares;
* issuer and bond OU parameters: same-bond and cross-bond **variograms** plus the residual level variance, fitted by bounded soft-L1 non-linear least squares;
* factor volatility: weekly differences of the group time effects, net of their estimation error.

An early version used the *total* residual variance in that error term and collapsed every factor volatility to the floor. The persistent issuer premium cancels in weekly differences, so only the non-persistent variance belongs there (see the audit log).

Full MLE through the prediction-error decomposition was considered and rejected. It costs about 1 s per likelihood evaluation and is less robust to the fat tails in OTC prints. The moment estimator runs in under 100 ms.

## 4. Calibration

Score: `s = |x - mu| / (sigma · sqrt(lambda_t))`, where `lambda_t` is an EWMA (half-life 100 prints) of past squared standardised errors. `lambda_t` is computed *before* the print arrives, so the score is predictable and any conformal guarantee carries over.

**Mondrian ACI.** One adaptive conformal controller per staleness bucket (≤7d, 8-30d, 31-120d, >120d/never) and per level. The thresholds are finite-sample conformal quantiles of a 1000-score sliding window, held in sorted order so each lookup is O(1). Gibbs & Candès (2021) bound the long-run miscoverage deterministically for *any* sequence: `|miss − α| ≤ (max(α₁, 1−α₁) + γ)/(γT)`. Edge cases follow the proof: α_t ≤ 0 gives an unbounded interval and α_t ≥ 1 gives the empty set. Monotone rearrangement then nests the levels. It only widens intervals, so the guarantee still holds for what is reported.

**Ablation of the volatility scaling (90-day stress window, 90% target):**

| market | plain ACI | + vol-scaled score |
|---|---|---|
| seed 42 | 84.9% | 92.1% |
| seed 2024 | 87.0% | 91.5% |
| sample (seed 7) | 89.2% | 89.9% |

Overall coverage and interval score were unchanged to within 0.3%.

## 5. Event sourcing

Each print is processed as predict → score → update. `ingest` is idempotent per `trade_id`. An out-of-order arrival triggers a deterministic replay of the log, so state depends only on the *set* of events, never on their arrival order. `test_order_independence_and_late_arrivals` checks bit-for-bit equality. `replay_until(d)` rebuilds the engine as it stood at any past date.

## 6. Evaluation protocol

* Walk-forward over 337 out-of-sample days. Fitting uses only data up to `train_end`. `test_no_lookahead_in_fitting` corrupts every later print and asserts the fitted model is bit-identical.
* Baselines are computed causally from the same stream:
  * **matrix pricing**: median spread of the trailing 28 days in the same rating notch × tenor cell, falling back to coarser cells;
  * **last traded spread**: carry the bond's own last spread forward.
* Statistics:
  * day-block bootstrap CIs for coverage, because prints on the same day are dependent;
  * Diebold-Mariano with Newey-West variance for accuracy differences;
  * a 5-seed re-simulation (`make bench`) for out-of-sample generalisation.

## 7. Known limitations

* No embedded options (calls and puts), amortisation or floating coupons. The `Bond` type is a bullet, fixed-coupon instrument.
* Ex-coupon and record-date conventions and T+1 settlement are ignored: settlement is the trade date.
* Issuer-vs-bond variance split is weakly identified: on the sample market the moments give issuer sd 0.065 / half-life 72d and bond sd 0.10 / 29d versus simulated 0.12 / 90d and 0.05 / 40d. The *total* idiosyncratic variance (0.0147 vs 0.0169) is close, which is what pricing uses; few multi-bond issuers trade often enough to separate the two.
* The fair-value interval is model-based. In simulation it over-covers slightly (≈92% at a 90% target).
* The simulator was written by the same author as the model. Misspecification was built in on purpose (jumps, Student-t noise, stochastic volatility, rating lags), but real data would be the real test.
