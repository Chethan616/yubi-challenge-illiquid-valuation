"""System invariants of the valuation engine."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from ivp.data.loader import validate
from ivp.model.engine import ValuationEngine
from ivp.model.statespace import FactorBank, Hyperparams, IssuerFilter, joint_update
from ivp.model.systematic import pava


def _quotes(eng, as_of, isins):
    return {i: eng.quote(i, as_of).to_dict() for i in isins}


def _alive(eng, d, n=40):
    return [i for i, m in eng.meta.items() if m.bond.is_alive(d)][:n]


# ---------------------------------------------------------------- causality
def test_no_lookahead_in_state(fitted_engine, data, train_end):
    """Valuations at date d depend only on events dated <= d."""
    d = data.trading_dates[int(0.7 * len(data.trading_dates))]
    replayed = fitted_engine.replay_until(d)
    fresh = ValuationEngine(data).fit(train_end)
    fresh.ingest(data.trades[data.trades["date"] <= d])
    isins = _alive(fresh, d)
    assert _quotes(replayed, d, isins) == _quotes(fresh, d, isins)


def test_no_lookahead_in_fitting(data, market_dir, train_end):
    """Corrupting every print after train_end leaves the fitted model bit-identical."""
    base = ValuationEngine(data).fit(train_end)
    trades = pd.read_csv(market_dir / "trades.csv")
    future = pd.to_datetime(trades["date"]).dt.date > train_end
    trades.loc[future, "clean_price"] = trades.loc[future, "clean_price"] * 0.8
    corrupted = validate(pd.read_csv(market_dir / "bonds.csv"), pd.read_csv(market_dir / "ratings.csv"),
                         trades, pd.read_csv(market_dir / "gsec_curve.csv"))
    other = ValuationEngine(corrupted).fit(train_end)
    assert base.hp == other.hp
    np.testing.assert_array_equal(base.surface.notch, other.surface.notch)


# ---------------------------------------------------------------- event-sourcing
def test_order_independence_and_late_arrivals(fitted_engine, data, train_end):
    """Final state depends only on the *set* of prints, not their arrival order."""
    eng = ValuationEngine(data).fit(train_end)
    test = data.trades[data.trades["date"] > train_end]
    rng = np.random.default_rng(0)
    shuffled = test.sample(frac=1.0, random_state=1)
    chunks = [shuffled.iloc[idx] for idx in np.array_split(np.arange(len(shuffled)), 7)]
    rng.shuffle(chunks)
    for c in chunks:
        eng.ingest(c)
    d = data.trading_dates[-1]
    isins = _alive(eng, d)
    assert _quotes(eng, d, isins) == _quotes(fitted_engine, d, isins)
    assert len(eng.scored) == len(fitted_engine.scored)


def test_ingest_is_idempotent(engine, data):
    d = data.trading_dates[-1]
    isins = _alive(engine, d, 10)
    before = _quotes(engine, d, isins)
    assert engine.ingest(data.trades) == 0
    assert engine.ingest(data.trades.tail(50)) == 0
    assert _quotes(engine, d, isins) == before


def test_deterministic_rebuild(data, train_end):
    a = ValuationEngine(data).fit(train_end)
    b = ValuationEngine(data).fit(train_end)
    a.ingest(data.trades)
    b.ingest(data.trades)
    d = data.trading_dates[-1]
    assert _quotes(a, d, _alive(a, d)) == _quotes(b, d, _alive(b, d))


# ---------------------------------------------------------------- quote structure
def test_interval_nesting_and_ordering(fitted_engine, data):
    d = data.trading_dates[-1]
    levels = sorted(fitted_engine.cfg.levels)
    for isin in _alive(fitted_engine, d, 200):
        q = fitted_engine.quote(isin, d)
        prev_ci, prev_pi = (q.clean_price, q.clean_price), (q.clean_price, q.clean_price)
        for lvl in levels:
            lo, hi = q.fair_ci[lvl]
            assert lo <= prev_ci[0] + 1e-12 and hi >= prev_ci[1] - 1e-12
            prev_ci = (lo, hi)
            plo, phi = q.trade_pi[lvl]
            if plo is not None:
                assert plo <= prev_pi[0] + 1e-12 and phi >= prev_pi[1] - 1e-12
                prev_pi = (plo, phi)
        assert q.fair_ci[0.9][0] < q.clean_price < q.fair_ci[0.9][1]


def test_uncertainty_grows_with_staleness(fitted_engine, data):
    """With no new information, posterior variance is non-decreasing in the horizon."""
    d = data.trading_dates[-1]
    for isin in _alive(fitted_engine, d, 60):
        horizon = [d + timedelta(days=k) for k in (0, 5, 30, 90, 250)]
        horizon = [h for h in horizon if fitted_engine.meta[isin].bond.is_alive(h)]
        sig = [fitted_engine.quote(isin, h).sigma_fair for h in horizon]
        assert all(b >= a - 1e-12 for a, b in zip(sig, sig[1:])), (isin, sig)


def test_idiosyncratic_signal_decays_toward_comparables(fitted_engine, data):
    d = data.trading_dates[-1]
    for isin in _alive(fitted_engine, d, 60):
        m = fitted_engine.meta[isin].bond
        far = d + timedelta(days=4 * 365)
        if not m.is_alive(far):
            continue
        near_q, far_q = fitted_engine.quote(isin, d), fitted_engine.quote(isin, far)
        assert abs(far_q.components_bps["bond_basis"]) <= abs(near_q.components_bps["bond_basis"]) + 1e-9
        assert abs(far_q.components_bps["bond_basis"]) < 1.0


def test_rating_monotonicity_of_surface(fitted_engine):
    notch = fitted_engine.surface.notch
    assert np.all(np.diff(notch) >= 0), notch


@pytest.mark.parametrize("seed", range(5))
def test_pava_is_isotonic_and_mean_preserving(seed):
    rng = np.random.default_rng(seed)
    y, w = rng.normal(size=12), rng.uniform(0.1, 3, size=12)
    out = pava(y, w)
    assert np.all(np.diff(out) >= -1e-12)
    assert np.dot(out, w) == pytest.approx(np.dot(y, w))


# ---------------------------------------------------------------- bounded influence
def test_single_print_influence_is_bounded():
    hp = Hyperparams((0.1, 0.1, 0.1, 0.1), 0.1, 0.25, 0.05, 0.1, 0.03, 0.06, clip=3.5)
    for y in (1e3, -1e3, 50.0, 0.5):
        f = FactorBank(hp, 0)
        f.var[:] = 0.01
        iss = IssuerFilter(hp, 0)
        j = iss.ensure("B")
        Pa, PH = f.var[1], iss.P[:, 0] + iss.P[:, j]
        S = Pa + PH[0] + PH[j] + hp.noise_var(5.0)
        m_before = iss.m.copy()
        joint_update(f, 1, iss, j, y, hp.noise_var(5.0), hp.clip)
        bound_issuer = np.abs(PH / S) * hp.clip * np.sqrt(S)
        assert np.all(np.abs(iss.m - m_before) <= bound_issuer + 1e-12)
        assert abs(f.mean[1]) <= Pa / S * hp.clip * np.sqrt(S) + 1e-12
