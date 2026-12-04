"""Property-based invariants of the bond-math layer (Hypothesis generates the term sheets)."""

from datetime import date, timedelta

import numpy as np
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from ivp.bondmath import (
    Bond,
    clean_price_from_yield,
    clean_price_from_zspread,
    generate_schedule,
    risk_measures,
    year_fraction,
    yield_from_clean_price,
    zspread_from_clean_price,
)
from ivp.curves.nss import NSSCurve

SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
CURVE = NSSCurve((0.071, -0.009, 0.006, 0.002), 2.0, 8.0)

dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2045, 12, 31))


@st.composite
def bond_and_settle(draw):
    issue = draw(st.dates(min_value=date(2010, 1, 1), max_value=date(2030, 1, 1)))
    tenor_days = draw(st.integers(min_value=40, max_value=30 * 365))
    maturity = issue + timedelta(days=tenor_days)
    freq = draw(st.sampled_from([1, 2, 4, 12]))
    dc = draw(st.sampled_from(["ACT/365F", "ACT/360", "30/360", "30E/360", "ACT/ACT-ISDA", "ACT/ACT-ICMA"]))
    coupon = draw(st.sampled_from([0.0, 0.0001]) | st.floats(min_value=0.0, max_value=0.20))
    bond = Bond("PROP", issue, maturity, coupon, freq, dc)
    offset = draw(st.integers(min_value=0, max_value=tenor_days - 1))
    settle = issue + timedelta(days=offset)
    assume(bond.future_cashflows(settle)[0].size > 0)
    return bond, settle


@SETTINGS
@given(bond_and_settle(), st.floats(min_value=0.005, max_value=0.30))
def test_yield_price_round_trip(bs, y):
    bond, settle = bs
    for conv in ("street", "xirr"):
        p = clean_price_from_yield(bond, settle, y, conv)
        assert abs(yield_from_clean_price(bond, settle, p, conv) - y) < 1e-9


@SETTINGS
@given(bond_and_settle(), st.floats(min_value=-0.002, max_value=0.15))
def test_zspread_price_round_trip(bs, z):
    bond, settle = bs
    p = clean_price_from_zspread(bond, settle, CURVE, z)
    assert abs(zspread_from_clean_price(bond, settle, CURVE, p) - z) < 1e-9


@SETTINGS
@given(bond_and_settle(), st.floats(min_value=0.0, max_value=0.2), st.floats(min_value=1e-4, max_value=0.05))
def test_price_strictly_decreasing_and_convex_in_spread(bs, z, dz):
    bond, settle = bs
    p0, p1, p2 = clean_price_from_zspread(bond, settle, CURVE, np.array([z, z + dz, z + 2 * dz]))
    assert p1 < p0
    assert p0 - 2 * p1 + p2 > -1e-9  # convexity


@SETTINGS
@given(bond_and_settle(), st.floats(min_value=0.005, max_value=0.30))
def test_risk_measures_well_formed(bs, y):
    bond, settle = bs
    rm = risk_measures(bond, settle, y)
    assert rm["dirty_price"] > 0 and rm["convexity"] > 0
    assert 0 < rm["modified_duration"] <= rm["macaulay_duration"] <= bond.years_to_maturity(settle) + 0.02


@SETTINGS
@given(bond_and_settle())
def test_accrued_interest_bounds(bs):
    bond, settle = bs
    k = bond.current_period(settle)
    ai = bond.accrued_interest(settle)
    assert 0.0 <= ai <= bond.coupon_amounts[k] + 1e-12
    assert bond.accrued_interest(bond.accrual_dates[k]) == 0.0


@SETTINGS
@given(st.dates(min_value=date(2005, 1, 1), max_value=date(2035, 1, 1)),
       st.integers(min_value=8, max_value=40 * 365), st.sampled_from([1, 2, 4, 12]))
def test_schedule_well_formed(issue, days, freq):
    maturity = issue + timedelta(days=days)
    s = generate_schedule(issue, maturity, freq)
    assert s[0] == issue and s[-1] == maturity
    assert all(b > a for a, b in zip(s, s[1:]))
    assert all((b - a).days >= 7 for a, b in zip(s, s[1:]))
    assert len(s) - 1 <= days / 365.25 * freq + 2


@SETTINGS
@given(dates, dates, dates)
def test_actual_day_counts_are_additive(a, b, c):
    a, b, c = sorted([a, b, c])
    for dc in ("ACT/365F", "ACT/360", "ACT/ACT-ISDA"):
        total = year_fraction(a, c, dc)
        assert abs(total - (year_fraction(a, b, dc) + year_fraction(b, c, dc))) < 1e-12


@SETTINGS
@given(dates, dates)
def test_thirty_360_close_to_actual(a, b):
    a, b = sorted([a, b])
    for dc in ("30/360", "30E/360"):
        assert abs(year_fraction(a, b, dc) - (b - a).days / 365.25) <= 0.02 + 0.003 * (b - a).days / 365.25
