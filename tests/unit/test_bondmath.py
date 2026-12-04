"""Bond-math unit tests against published reference values and closed forms."""

from datetime import date

import numpy as np
import pytest

from ivp.bondmath import (
    Bond,
    BusinessDayConvention,
    DayCount,
    HolidayCalendar,
    add_months,
    clean_price_from_yield,
    clean_price_from_zspread,
    generate_schedule,
    risk_measures,
    year_fraction,
    yield_from_clean_price,
    zspread_from_clean_price,
)
from ivp.curves.nss import NSSCurve

FLAT_7 = NSSCurve((0.07, 0.0, 0.0, 0.0), 2.0, 8.0)


# ------------------------------------------------------------------ day counts
class TestDayCount:
    # ISDA "EMU and market conventions" worked example: 1 Nov 2003 -> 1 May 2004
    S, E = date(2003, 11, 1), date(2004, 5, 1)

    def test_act_act_isda_reference(self):
        assert year_fraction(self.S, self.E, "ACT/ACT-ISDA") == pytest.approx(61 / 365 + 121 / 366, abs=1e-15)

    def test_act_act_icma_reference(self):
        yf = year_fraction(self.S, self.E, "ACT/ACT-ICMA", period_start=self.S, period_end=self.E, frequency=2)
        assert yf == pytest.approx(0.5, abs=1e-15)

    def test_act_365f_and_act_360(self):
        assert year_fraction(self.S, self.E, "ACT/365F") == pytest.approx(182 / 365)
        assert year_fraction(self.S, self.E, "ACT/360") == pytest.approx(182 / 360)

    @pytest.mark.parametrize(
        "d1,d2,bond_basis,eurobond",
        [
            (date(2020, 1, 31), date(2020, 3, 31), 60, 60),
            (date(2020, 1, 15), date(2020, 3, 31), 76, 75),  # D2=31 kept unless D1>=30 (Bond Basis)
            (date(2020, 1, 30), date(2020, 3, 31), 60, 60),
            (date(2019, 2, 28), date(2019, 8, 31), 183, 182),
        ],
    )
    def test_thirty_360_variants(self, d1, d2, bond_basis, eurobond):
        assert year_fraction(d1, d2, DayCount.THIRTY_360) * 360 == pytest.approx(bond_basis)
        assert year_fraction(d1, d2, DayCount.THIRTY_E_360) * 360 == pytest.approx(eurobond)

    def test_act_act_isda_full_leap_year_is_one(self):
        assert year_fraction(date(2004, 1, 1), date(2005, 1, 1), "ACT/ACT-ISDA") == pytest.approx(1.0)

    def test_negative_interval_is_antisymmetric(self):
        assert year_fraction(self.E, self.S, "ACT/365F") == -year_fraction(self.S, self.E, "ACT/365F")

    def test_icma_requires_reference_period(self):
        with pytest.raises(ValueError):
            year_fraction(self.S, self.E, "ACT/ACT-ICMA")

    def test_aliases_and_rejection(self):
        assert DayCount.parse("act/365") is DayCount.ACT_365F
        assert DayCount.parse("Bond Basis") is DayCount.THIRTY_360
        with pytest.raises(ValueError):
            DayCount.parse("BUS/252")


# ------------------------------------------------------------------ schedules
class TestSchedule:
    def test_add_months_clamps_and_eom(self):
        assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
        assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)
        assert add_months(date(2023, 2, 28), 6, end_of_month=True) == date(2023, 8, 31)
        assert add_months(date(2023, 2, 28), 6, end_of_month=False) == date(2023, 8, 28)

    def test_regular_annual(self):
        s = generate_schedule(date(2020, 3, 15), date(2025, 3, 15), 1)
        assert s == [date(y, 3, 15) for y in range(2020, 2026)]

    def test_short_front_stub(self):
        s = generate_schedule(date(2020, 1, 10), date(2022, 6, 30), 2)
        assert s[0] == date(2020, 1, 10) and s[1] == date(2020, 6, 30) and s[-1] == date(2022, 6, 30)

    def test_tiny_stub_is_merged(self):
        s = generate_schedule(date(2020, 6, 27), date(2022, 6, 30), 1)
        assert s == [date(2020, 6, 27), date(2021, 6, 30), date(2022, 6, 30)]

    def test_end_of_month_roll(self):
        s = generate_schedule(date(2022, 2, 28), date(2024, 2, 29), 2)
        assert date(2023, 8, 31) in s and date(2023, 2, 28) in s

    def test_business_day_conventions(self):
        cal = HolidayCalendar(frozenset({date(2024, 8, 15)}))  # Independence Day
        sat = date(2024, 8, 31)
        assert cal.adjust(sat, BusinessDayConvention.FOLLOWING) == date(2024, 9, 2)
        assert cal.adjust(sat, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2024, 8, 30)
        assert cal.adjust(date(2024, 8, 15), BusinessDayConvention.FOLLOWING) == date(2024, 8, 16)
        assert cal.adjust(sat, BusinessDayConvention.UNADJUSTED) == sat

    def test_invalid_inputs(self):
        with pytest.raises(ValueError):
            generate_schedule(date(2020, 1, 1), date(2019, 1, 1), 1)
        with pytest.raises(ValueError):
            generate_schedule(date(2020, 1, 1), date(2025, 1, 1), 3)


# ------------------------------------------------------------------ pricing
class TestPricing:
    def test_zero_coupon_closed_form(self):
        b = Bond("ZC", date(2020, 1, 1), date(2030, 1, 1), 0.0)
        settle = date(2024, 6, 3)
        t = (b.pay_dates[-1] - settle).days / 365
        assert clean_price_from_zspread(b, settle, FLAT_7, 0.01) == pytest.approx(100 * np.exp(-0.08 * t), rel=1e-13)

    def test_icma_regular_coupons_are_exact(self):
        b = Bond("X", date(2020, 2, 15), date(2025, 2, 15), 0.08, 2, "ACT/ACT-ICMA")
        np.testing.assert_allclose(b.coupon_amounts, 4.0, rtol=0, atol=1e-12)

    def test_act365_coupon_reflects_leap_year(self):
        b = Bond("X", date(2023, 3, 1), date(2025, 3, 1), 0.0730, 1, "ACT/365F")
        assert b.coupon_amounts[0] == pytest.approx(7.30 * 366 / 365)  # period spans 29 Feb 2024
        assert b.coupon_amounts[1] == pytest.approx(7.30)

    def test_accrued_interest(self):
        b = Bond("X", date(2020, 2, 15), date(2025, 2, 15), 0.08, 2, "ACT/ACT-ICMA")
        assert b.accrued_interest(date(2021, 2, 15)) == 0.0
        # 2021-02-15 -> 2021-05-17 = 91 days of a 181-day period
        assert b.accrued_interest(date(2021, 5, 17)) == pytest.approx(4.0 * 91 / 181)

    def test_par_yield_round_trip(self):
        b = Bond("X", date(2021, 6, 1), date(2031, 6, 1), 0.0815, 2, "30/360")
        settle = date(2024, 1, 10)
        for conv in ("street", "xirr"):
            p = clean_price_from_yield(b, settle, 0.09, conv)
            assert yield_from_clean_price(b, settle, p, conv) == pytest.approx(0.09, abs=1e-12)

    def test_zspread_round_trip(self):
        b = Bond("X", date(2021, 6, 1), date(2031, 6, 1), 0.0815, 1)
        settle = date(2024, 1, 10)
        p = clean_price_from_zspread(b, settle, FLAT_7, 0.0234)
        assert zspread_from_clean_price(b, settle, FLAT_7, p) == pytest.approx(0.0234, abs=1e-12)

    def test_vectorised_matches_scalar(self):
        b = Bond("X", date(2021, 6, 1), date(2031, 6, 1), 0.0815, 4)
        settle = date(2024, 1, 10)
        zs = np.array([-0.002, 0.0, 0.01, 0.05])
        vec = clean_price_from_zspread(b, settle, FLAT_7, zs)
        np.testing.assert_allclose(vec, [clean_price_from_zspread(b, settle, FLAT_7, float(z)) for z in zs], rtol=1e-14)

    def test_duration_matches_finite_difference(self):
        b = Bond("X", date(2021, 6, 1), date(2033, 6, 1), 0.075, 2)
        settle, y, h = date(2024, 3, 4), 0.082, 1e-6
        rm = risk_measures(b, settle, y)
        up = clean_price_from_yield(b, settle, y + h) + b.accrued_interest(settle)
        dn = clean_price_from_yield(b, settle, y - h) + b.accrued_interest(settle)
        p0 = rm["dirty_price"]
        assert -(up - dn) / (2 * h) / p0 == pytest.approx(rm["modified_duration"], rel=1e-6)
        assert (up - 2 * p0 + dn) / h**2 / p0 == pytest.approx(rm["convexity"], rel=1e-3)

    def test_settlement_outside_life_rejected(self):
        b = Bond("X", date(2021, 6, 1), date(2024, 6, 1), 0.08)
        with pytest.raises(ValueError):
            b.accrued_interest(date(2024, 6, 1))
        with pytest.raises(ValueError):
            b.future_cashflows(date(2021, 5, 31))

    def test_bad_term_sheets_rejected(self):
        with pytest.raises(ValueError):
            Bond("X", date(2025, 1, 1), date(2024, 1, 1), 0.08)
        with pytest.raises(ValueError):
            Bond("X", date(2020, 1, 1), date(2024, 1, 1), -0.01)
        with pytest.raises(ValueError):
            Bond("X", date(2020, 1, 1), date(2024, 1, 1), 0.08, frequency=3)

    def test_unattainable_price_raises_not_diverges(self):
        b = Bond("X", date(2021, 6, 1), date(2031, 6, 1), 0.08)
        with pytest.raises(ValueError):
            zspread_from_clean_price(b, date(2024, 1, 10), FLAT_7, 1e6)
        with pytest.raises(ValueError):
            zspread_from_clean_price(b, date(2024, 1, 10), FLAT_7, -5.0)


# ------------------------------------------------------------------ curve
class TestNSS:
    def test_recovers_exact_nss_curve(self):
        true = NSSCurve((0.071, -0.01, 0.006, 0.002), 2.0, 7.0)
        t = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])
        fit = NSSCurve.fit(t, true(t))
        np.testing.assert_allclose(fit(t), true(t), atol=2e-6)

    def test_short_end_limit_is_finite(self):
        c = NSSCurve((0.07, -0.01, 0.005, 0.002), 2.0, 8.0)
        assert c(0.0) == pytest.approx(0.06)
        assert np.isfinite(c(1e-12))

    def test_rejects_degenerate_input(self):
        with pytest.raises(ValueError):
            NSSCurve.fit(np.array([1.0, 2.0]), np.array([0.07, 0.071]))
        with pytest.raises(ValueError):
            NSSCurve.fit(np.array([0.0, 1, 2, 3]), np.array([0.07] * 4))
