# Illiquid Bond Valuation Engine

**Yubi Engineering Campus Challenge · Problem 2: Illiquid Asset Valuation & Uncertainty Calibration**

This engine values corporate bonds that rarely or never trade. For every bond it outputs:

* a **point estimate** of the price;
* a **fair-value interval**;
* a **trade-price interval** with a distribution-free coverage guarantee. This guarantee is checked by an adversarial test suite and holds through a market stress shock.

```bash
make run          # build the container and run the whole pipeline end to end (~20 s of compute)
```

![ci](https://github.com/Chethan616/yubi-challenge-illiquid-valuation/actions/workflows/ci.yml/badge.svg)

---

## Results

**Sample market:** 416 bonds, 120 issuers, 15,500 prints, 337 out-of-sample days with a credit-stress shock. **Robustness study:** 5 independently simulated markets (`make bench`).

| What | Ours | Gaussian model | Static conformal | Matrix pricing | Last traded |
|---|---|---|---|---|---|
| 90% trade-interval coverage (target 90%) | **89.9%** (95% CI 89.2–90.5) | 90.5% | 90.4% | – | – |
| …inside the 90-day stress window | **89.9%** | 83.6% | 83.6% | – | – |
| …5-seed mean ± sd | **90.0% ± 0.1** | 88.8% ± 0.9 | – | – | – |
| …5-seed stress window | **90.6% ± 1.4** | 82.1% ± 4.2 | – | – | – |
| Next-print spread error (MAE) | **14.6 bps** | – | – | 31.4 bps | 19.9 bps |
| Fair-value price error vs ground truth (MAE, ₹/100) | **0.58** | – | – | 1.42 | 1.04 |
| Bonds silent >120 days or never traded, coverage | **89.1%** | – | – | – | – |
| Quote latency p50 / p99 | **0.34 / 0.50 ms** | | | | |

The accuracy gains are statistically significant: Diebold-Mariano p = 2e-73 against matrix pricing and 3e-22 against last traded. Full numbers are in [`docs/results/metrics.json`](docs/results/metrics.json) and [`docs/results/robustness.json`](docs/results/robustness.json). The interactive report is [`docs/results/report.html`](docs/results/report.html); download it and open it in a browser.

---

## How to run

| Command | What it does |
|---|---|
| `make run` | Builds the Docker image and runs simulate → fit → walk-forward backtest → report. Writes `reports/metrics.json`, `reports/valuations.csv`, `reports/scored_prints.csv` and `reports/report.html`. |
| `make test` | Runs the full test suite inside the container. |
| `make bench` | Re-simulates 5 independent markets and reports mean/sd of every metric. |
| `make serve` | Starts the REST API on `:8000`, with OpenAPI docs at `/docs`. |
| `make local` / `make local-test` | The same pipeline and tests without Docker (needs [uv](https://docs.astral.sh/uv/)). |

Without `make`:

```bash
docker build -t yubi-ivp . && docker run --rm -v "$PWD/reports:/app/reports" yubi-ivp
```

**On your own data.** Drop four CSVs into a folder and run `docker run --rm -v "$PWD/mydata:/app/mydata" yubi-ivp run --data mydata`. The schemas are listed below.

**Reproducibility.**
* Base image pinned at `python:3.11.9-slim-bookworm`.
* Every dependency is hash-locked in `requirements.lock` and installed with `pip --require-hashes`.
* Seeds are fixed, CSV output is byte-identical across operating systems, and `PYTHONHASHSEED=0`.

---

## Architecture and execution flow

```mermaid
flowchart LR
    subgraph Ingest
      A[trades.csv<br/>bonds.csv<br/>ratings.csv<br/>gsec_curve.csv] --> B[Schema validation<br/>+ quarantine]
      B --> C[NSS risk-free curve<br/>per day]
      C --> D["Print → Z-spread → x = log(Z+25bp)"]
    end
    subgraph Model
      D --> E[Static surface<br/>rating·tenor·sector·seniority<br/>Huber ridge + isotonic]
      D --> F[Market factors a_g<br/>4 random walks]
      D --> G[Issuer Kalman filters<br/>issuer OU + bond OU]
      E & F & G --> H[Predict μ, σ]
    end
    subgraph Calibrate
      H --> I[Vol-scaled score<br/>Mondrian ACI per staleness bucket]
    end
    I --> J[Quote: price, YTM, Z-spread,<br/>fair CI, trade PI, grade, waterfall]
    J --> K[CLI · REST API · HTML report]
```

For each print, the engine **predicts, scores, then updates**. The pre-trade prediction is scored against the print, which drives the online calibrator, and only then does the print update the state. This makes the backtest exactly what production would have seen.

| Layer | Module | Key idea |
|---|---|---|
| Bond math | `src/ivp/bondmath` | Day counts ACT/365F, ACT/360, 30/360, 30E/360, ACT/ACT ISDA and ICMA. Backward schedules with stubs and EOM rules, business-day calendars. Z-spread, street and SEBI-XIRR yields, duration, convexity, DV01. |
| Curve | `src/ivp/curves/nss.py` | Nelson-Siegel-Svensson: decays profiled on a grid, betas by linear LS. Deterministic and about 1 ms per curve. |
| Data | `src/ivp/data` | Validating loader with a quarantine that records a reason per row, plus a market simulator with ground truth. |
| Model | `src/ivp/model` | Static spread surface, market factors, per-issuer Kalman filters, moment-based hyperparameters, conformal calibration, event-sourced engine. |
| Evaluation | `src/ivp/evaluation` | Causal walk-forward backtest, matrix and last-trade baselines, block bootstrap, Diebold-Mariano, HTML report. |
| Serving | `src/ivp/api`, `src/ivp/cli.py` | FastAPI (single writer, many readers) and the CLI. |

The maths and the rejected alternatives are in **[docs/DESIGN.md](docs/DESIGN.md)**.

### Model in one line

```
log(Z + 25bp) = Surface(rating, tenor, sector, seniority, size) + MarketFactor_g(t) + Issuer_I(t) + Basis_j(t) + noise(notional)
                 static, isotonic in rating                          random walk          OU             OU      Var = c0² + c1²/size
```

A stale bond still moves with its rating bucket through the factor, and learns from sister bonds through the issuer state. Its own basis decays toward comparables, and its uncertainty grows toward the stationary variance. The conformal layer then fixes the scale with a guarantee that does not assume the model is right.

---

## Tests (90 in total, all automated)

| Suite | What it proves |
|---|---|
| `tests/unit` | Bond math against ISDA reference values (ACT/ACT ISDA 0.497724…, ICMA 0.5, 30/360 variants), closed forms, leap-year coupons, duration = finite difference, NSS recovery. |
| `tests/invariants/test_bondmath_properties.py` | **Property-based (Hypothesis).** Price↔yield and price↔Z-spread round trips to 1e-9. Price strictly decreasing and convex in spread. Accrued interest within [0, coupon]. Schedules well-formed. ACT day counts additive. |
| `tests/invariants/test_conformal_guarantees.py` | The **ACI long-run bound holds for adversarial sequences**: always-just-outside, alternating, 10× regime shift, Cauchy, drift. Split-conformal finite-sample validity. Nesting and Mondrian independence. |
| `tests/invariants/test_engine_invariants.py` | **No look-ahead**, in state and in fitting (corrupting future prints leaves the fit bit-identical). **Order independence and late arrivals.** Idempotent ingest. Deterministic rebuild. Interval nesting. Variance non-decreasing in staleness. Basis decays to comparables. Rating monotonicity. **Bounded single-print influence.** |
| `tests/adversarial` | Fat-finger prints (5 points off → < ₹0.25 move). Wash-trading campaign. Duplicate and invalid submissions. Absurd prices. Coverage through the stress regime. Cold-start issuers. Rating monotonicity of new term sheets. Matured or unknown bonds. Quarantine of malformed rows. |
| `tests/integration` | The CLI produces all artefacts, simulation is byte-deterministic, and the REST API covers quotes, term sheets, trade submission and idempotency. |

---

## Input contract

| File | Columns |
|---|---|
| `bonds.csv` | `isin, issuer_id, sector, seniority, issue_date, maturity_date, coupon, frequency, day_count, issue_size_cr` |
| `ratings.csv` | `date, issuer_id, rating`: published rating actions (AAA … BBB-) |
| `trades.csv` | `trade_id, date, isin, clean_price, notional_cr` |
| `gsec_curve.csv` | `date, tenor, zero_rate`: continuously compounded zero rates (FBIL-style) |

`data/sample/` holds a committed example. Its `truth/` sub-folder (simulation only) contains the latent fair spreads used to score fair-value accuracy.

## API

```bash
curl localhost:8000/v1/quote/INE7V7AJG000                # value any bond as of the latest date
curl -X POST localhost:8000/v1/quote/term-sheet -H 'content-type: application/json' \
  -d '{"isin":"NEWPP01","issuer_id":"NEWCO","rating":"A+","sector":"Manufacturing","seniority":"secured",
       "issue_date":"2024-06-03","maturity_date":"2029-06-03","coupon":0.0925}'   # price a private placement
curl -X POST localhost:8000/v1/trades -H 'content-type: application/json' \
  -d '[{"trade_id":"T1","date":"2024-12-27","isin":"INE7V7AJG000","clean_price":98.4,"notional_cr":10}]'
```

Each quote returns the clean price, XIRR yield, Z-spread, fair-value CI and trade PI (50–99%), a confidence grade (A–D), staleness, evidence counts and a spread waterfall (systematic → market factor → issuer → bond basis, in bps).

## Repository layout

```
├── README.md            this file
├── SUBMISSION.md        technical write-up (≤ 800 words)
├── Dockerfile           pinned, hash-locked, non-root runtime
├── Makefile             run / test / bench / serve
├── pyproject.toml       dependency spec (uv.lock + requirements.lock pin everything)
├── src/ivp/             bondmath · curves · data · model · evaluation · api · cli
├── tests/               unit · invariants · adversarial · integration
├── data/sample/         committed sample market (+ ground truth)
└── docs/                DESIGN.md, AI audit notes, frozen results
```
