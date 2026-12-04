"""Adversarial and edge-case behaviour: manipulation, regime shifts, cold starts, bad data."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from ivp.bondmath import Bond
from ivp.data.loader import SchemaError, validate
from ivp.evaluation.backtest import run_backtest


def _liquid_isin(engine, d):
    counts = pd.Series(engine.bond_count)
    alive = [i for i in counts.sort_values(ascending=False).index if engine.meta[i].bond.is_alive(d + timedelta(days=5))]
    return alive[0]


# ---------------------------------------------------------------- manipulation
def test_fat_finger_print_has_bounded_impact(engine, data):
    d = data.trading_dates[-1]
    isin = _liquid_isin(engine, d)
    before = engine.quote(isin, d).clean_price
    nxt = d + timedelta(days=1)
    res = engine.submit(pd.DataFrame([{"trade_id": "ATTACK-1", "date": nxt, "isin": isin,
                                       "clean_price": before - 5.0, "notional_cr": 0.1}]))
    assert res["applied"] == 1
    after = engine.quote(isin, nxt).clean_price
    assert abs(after - before) < 0.25, (before, after)  # a naive last-price mark would move 5.00


def test_wash_trading_campaign_is_dampened(engine, data):
    """Ten small prints, all 3 points off-market, from a would-be manipulator."""
    d = data.trading_dates[-1]
    isin = _liquid_isin(engine, d)
    before = engine.quote(isin, d).clean_price
    nxt = d + timedelta(days=1)
    rows = [{"trade_id": f"WASH-{k}", "date": nxt, "isin": isin, "clean_price": before + 3.0,
             "notional_cr": 0.2} for k in range(10)]
    engine.submit(pd.DataFrame(rows))
    moved = engine.quote(isin, nxt).clean_price - before
    assert 0 <= moved < 1.5, moved  # moves toward the prints, far less than 3 points


def test_duplicate_and_invalid_submissions(engine, data):
    d = data.trading_dates[-1]
    isin = _liquid_isin(engine, d)
    row = {"trade_id": "DUP-1", "date": d, "isin": isin, "clean_price": 100.0, "notional_cr": 5.0}
    assert engine.submit(pd.DataFrame([row]))["applied"] == 1
    assert engine.submit(pd.DataFrame([row]))["duplicates"] == 1
    bad = pd.DataFrame([{**row, "trade_id": "BAD-1", "clean_price": -1.0},
                        {**row, "trade_id": "BAD-2", "isin": "UNKNOWN"},
                        {**row, "trade_id": "BAD-3", "date": date(1990, 1, 1)}])
    assert engine.submit(bad)["rejected"] == 3


def test_absurd_price_is_rejected_not_crashing(engine, data):
    d = data.trading_dates[-1]
    isin = _liquid_isin(engine, d)
    engine.submit(pd.DataFrame([{"trade_id": "ABSURD", "date": d, "isin": isin, "clean_price": 400.0,
                                 "notional_cr": 5.0}]))
    row = engine.obs[engine.obs["trade_id"] == "ABSURD"].iloc[0]
    assert row["reject"] in ("spread_below_floor", "no_spread_solution")


# ---------------------------------------------------------------- regime shift
def test_coverage_survives_stress_regime(market_dir):
    s = run_backtest(market_dir, verbose=False)["summary"]
    stress = next(r for r in s["coverage_by_regime"] if r["regime"] == "stress_90d")
    assert stress["aci_cov90"] >= 0.84
    assert stress["aci_cov90"] >= stress["gaussian_cov90"] - 0.01
    overall = next(r for r in s["calibration"] if r["level"] == 0.9)
    assert abs(overall["aci_mondrian"] - 0.9) < 0.02
    acc = s["next_trade_accuracy"]
    assert acc["model"]["mae_bps"] < acc["matrix"]["mae_bps"]


# ---------------------------------------------------------------- cold start
def _term_sheet(engine, isin, issuer, d):
    b = Bond(isin, d - timedelta(days=30), d + timedelta(days=5 * 365), 0.09, 1)
    return engine.register_bond(b, issuer, "NBFC", "secured", 300.0)


def test_new_issuer_quote_is_cold_and_wider(engine, data):
    d = data.trading_dates[-1]
    data.publish_rating("NEWCO-AA", d, "AA")
    _term_sheet(engine, "NEWBOND-1", "NEWCO-AA", d)
    q = engine.quote("NEWBOND-1", d)
    assert q.cold_start and q.bond_trade_count == 0
    # a known, traded AA issuer bond carries less uncertainty than a first-time issuer
    known = [engine.quote(i, d) for i in list(engine.bond_count)[:80]
             if engine.meta[i].bond.is_alive(d) and engine.quote(i, d).rating == "AA"]
    if known:
        assert q.sigma_fair > np.median([k.sigma_fair for k in known])


def test_worse_rating_means_lower_price(engine, data):
    d = data.trading_dates[-1]
    prices = []
    for r in ("AAA", "AA", "A", "BBB"):
        issuer = f"NEWCO-{r}"
        data.publish_rating(issuer, d, r)
        _term_sheet(engine, f"TS-{r}", issuer, d)
        prices.append(engine.quote(f"TS-{r}", d).clean_price)
    assert all(a > b for a, b in zip(prices, prices[1:])), prices


def test_quote_rejects_dead_or_unknown_bonds(engine, data):
    d = data.trading_dates[-1]
    matured = next(i for i, m in engine.meta.items() if m.bond.maturity_date <= d)
    with pytest.raises(ValueError):
        engine.quote(matured, d)
    with pytest.raises(KeyError):
        engine.quote("NOPE", d)
    data.publish_rating("UNRATED-SHADOW", date(2100, 1, 1), "AA")  # rating only in the far future
    _term_sheet(engine, "TS-UNRATED", "UNRATED-SHADOW", d)
    with pytest.raises(ValueError):
        engine.quote("TS-UNRATED", d)


def test_quote_cannot_rewind_past_horizon(engine, data):
    d = data.trading_dates[len(data.trading_dates) // 2]
    isin = next(i for i, m in engine.meta.items() if m.bond.is_alive(d))
    with pytest.raises(ValueError):
        engine.quote(isin, d)
    assert engine.replay_until(d).quote(isin, d).clean_price > 0


# ---------------------------------------------------------------- data quality
def test_quarantine_catches_bad_rows(market_dir):
    bonds = pd.read_csv(market_dir / "bonds.csv")
    trades = pd.read_csv(market_dir / "trades.csv")
    ratings = pd.read_csv(market_dir / "ratings.csv")
    gsec = pd.read_csv(market_dir / "gsec_curve.csv")
    bonds = pd.concat([bonds, bonds.head(1),  # duplicate isin
                       bonds.head(1).assign(isin="BADTERMS", maturity_date="2001-01-01")])
    first = trades.iloc[0]
    extra = pd.DataFrame([
        {**first, "trade_id": first["trade_id"]},  # duplicate id
        {**first, "trade_id": "X1", "clean_price": -3},
        {**first, "trade_id": "X2", "isin": "UNKNOWN"},
        {**first, "trade_id": "X3", "date": "not-a-date"},
        {**first, "trade_id": "X4", "date": "1999-01-04"},
    ])
    md = validate(bonds, ratings, pd.concat([trades, extra]), gsec)
    reasons = set(md.quarantine["reason"])
    assert {"duplicate_isin", "invalid_term_sheet", "duplicate_trade_id", "non_positive_value",
            "unknown_isin", "unparseable_field", "outside_bond_life"} <= reasons
    assert len(md.trades) == len(trades)


def test_missing_columns_fail_fast(market_dir):
    bonds = pd.read_csv(market_dir / "bonds.csv").drop(columns="coupon")
    with pytest.raises(SchemaError):
        validate(bonds, pd.read_csv(market_dir / "ratings.csv"), pd.read_csv(market_dir / "trades.csv"),
                 pd.read_csv(market_dir / "gsec_curve.csv"))
