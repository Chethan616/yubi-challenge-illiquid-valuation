"""Fixed-rate bond term sheet and its deterministic cash-flow schedule."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from functools import cached_property

import numpy as np

from .daycount import DayCount, year_fraction
from .schedule import (
    WEEKENDS_ONLY,
    BusinessDayConvention,
    HolidayCalendar,
    add_months,
    generate_schedule,
)

FACE = 100.0  # all prices are quoted per 100 of face value


@dataclass(frozen=True)
class Bond:
    """A bullet, fixed-coupon bond. ``coupon`` is an annual rate (0.0825 = 8.25%)."""

    isin: str
    issue_date: date
    maturity_date: date
    coupon: float
    frequency: int = 1
    day_count: DayCount = DayCount.ACT_365F
    bdc: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: HolidayCalendar = field(default=WEEKENDS_ONLY, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"{self.isin}: maturity {self.maturity_date} <= issue {self.issue_date}")
        if not (0.0 <= self.coupon < 1.0):
            raise ValueError(f"{self.isin}: coupon {self.coupon} outside [0, 1)")
        if self.frequency not in (1, 2, 4, 12):
            raise ValueError(f"{self.isin}: unsupported frequency {self.frequency}")
        object.__setattr__(self, "day_count", DayCount.parse(self.day_count))
        object.__setattr__(self, "bdc", BusinessDayConvention(self.bdc))

    # ------------------------------------------------------------------ schedule
    @cached_property
    def accrual_dates(self) -> list[date]:
        return generate_schedule(self.issue_date, self.maturity_date, self.frequency)

    def _reference_period(self, k: int) -> tuple[date, date]:
        """Regular (notional) period used by ACT/ACT-ICMA for accrual period k."""
        start, end = self.accrual_dates[k], self.accrual_dates[k + 1]
        notional_start = add_months(end, -12 // self.frequency)
        if k == 0 and start != notional_start:
            return notional_start, end  # stub period: quasi-coupon reference
        return start, end

    def _yf(self, k: int, start: date, end: date) -> float:
        ref_start, ref_end = self._reference_period(k)
        if self.day_count is DayCount.ACT_ACT_ICMA and k == 0 and start < ref_start:
            # long first stub: split across the two notional periods (ICMA Rule 251)
            prev_ref = add_months(ref_start, -12 // self.frequency)
            return year_fraction(
                start, ref_start, self.day_count,
                period_start=prev_ref, period_end=ref_start, frequency=self.frequency,
            ) + year_fraction(
                ref_start, end, self.day_count,
                period_start=ref_start, period_end=ref_end, frequency=self.frequency,
            )
        return year_fraction(
            start, end, self.day_count,
            period_start=ref_start, period_end=ref_end, frequency=self.frequency,
        )

    @cached_property
    def pay_dates(self) -> list[date]:
        return [self.calendar.adjust(d, self.bdc) for d in self.accrual_dates[1:]]

    @cached_property
    def coupon_amounts(self) -> np.ndarray:
        ad = self.accrual_dates
        return np.array(
            [self.coupon * FACE * self._yf(k, ad[k], ad[k + 1]) for k in range(len(ad) - 1)]
        )

    @cached_property
    def cashflow_amounts(self) -> np.ndarray:
        amounts = self.coupon_amounts.copy()
        amounts[-1] += FACE
        return amounts

    @cached_property
    def _pay_ordinals(self) -> np.ndarray:
        return np.array([d.toordinal() for d in self.pay_dates], dtype=np.int64)

    # ------------------------------------------------------------------ queries
    def is_alive(self, settle: date) -> bool:
        return self.issue_date <= settle < self.maturity_date

    def _check_settle(self, settle: date) -> None:
        if not self.is_alive(settle):
            raise ValueError(
                f"{self.isin}: settlement {settle} outside life [{self.issue_date}, {self.maturity_date})"
            )

    def current_period(self, settle: date) -> int:
        self._check_settle(settle)
        ad = self.accrual_dates
        lo, hi = 0, len(ad) - 2
        while lo < hi:  # last k with ad[k] <= settle
            mid = (lo + hi + 1) // 2
            if ad[mid] <= settle:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def accrued_interest(self, settle: date) -> float:
        k = self.current_period(settle)
        start = self.accrual_dates[k]
        if settle == start:
            return 0.0
        return self.coupon * FACE * self._yf(k, start, settle)

    def future_cashflows(self, settle: date) -> tuple[np.ndarray, np.ndarray]:
        """(times in ACT/365F years from settle, amounts) for flows paid strictly after settle."""
        self._check_settle(settle)
        mask = self._pay_ordinals > settle.toordinal()
        times = (self._pay_ordinals[mask] - settle.toordinal()) / 365.0
        return times, self.cashflow_amounts[mask]

    def years_to_maturity(self, settle: date) -> float:
        return (self.maturity_date - settle).days / 365.0
