"""Calendars, business-day adjustment and coupon schedule generation."""

from __future__ import annotations

import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


@dataclass(frozen=True)
class HolidayCalendar:
    """Weekends plus an explicit holiday set (e.g. RBI/NSE settlement holidays)."""

    holidays: frozenset[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() < 5 and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        if convention is BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d
        if convention is BusinessDayConvention.PRECEDING:
            return self._roll(d, -1)
        rolled = self._roll(d, +1)
        if convention is BusinessDayConvention.MODIFIED_FOLLOWING and rolled.month != d.month:
            return self._roll(d, -1)
        return rolled

    def _roll(self, d: date, step: int) -> date:
        cur = d
        for _ in range(30):  # no real calendar has 30 consecutive holidays
            cur = cur + timedelta(days=step)
            if self.is_business_day(cur):
                return cur
        raise ValueError(f"no business day within 30 days of {d}")


WEEKENDS_ONLY = HolidayCalendar()


def add_months(d: date, months: int, end_of_month: bool = False) -> date:
    """Shift by calendar months, clamping the day; optionally snap to month end."""
    total = d.year * 12 + (d.month - 1) + months
    year, month = divmod(total, 12)
    month += 1
    last = calendar.monthrange(year, month)[1]
    if end_of_month and d.day == calendar.monthrange(d.year, d.month)[1]:
        return date(year, month, last)
    return date(year, month, min(d.day, last))


def generate_schedule(issue: date, maturity: date, frequency: int) -> list[date]:
    """Unadjusted accrual boundaries [issue, c1, ..., maturity], rolled back from maturity.

    Backward generation leaves any irregular period at the front (short first stub),
    which is the market default for Indian corporate and G-sec issuance. Fragments
    shorter than 7 days are merged into the next period (long first stub) so that
    no accrual period is degenerate.
    """
    if frequency not in (1, 2, 4, 12):
        raise ValueError(f"unsupported coupon frequency {frequency}")
    if maturity <= issue:
        raise ValueError("maturity must be after issue date")
    step = 12 // frequency
    eom = maturity.day == calendar.monthrange(maturity.year, maturity.month)[1]
    dates = [maturity]
    k = 1
    while True:
        prev = add_months(maturity, -step * k, end_of_month=eom)
        if prev <= issue:
            break
        dates.append(prev)
        k += 1
    dates.append(issue)
    dates.reverse()
    if len(dates) > 2 and (dates[1] - dates[0]).days < 7:
        del dates[1]
    return dates
