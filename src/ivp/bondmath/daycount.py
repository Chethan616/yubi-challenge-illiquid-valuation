"""Day-count conventions.

Every convention maps (start, end) -> year fraction. ACT/ACT ICMA additionally
needs the regular coupon period that contains the accrual interval, because
its denominator is ``frequency * days_in_period`` rather than a calendar year.

References: ISDA 2006 Definitions s.4.16; ICMA Rule 251.
"""

from __future__ import annotations

import calendar
from datetime import date
from enum import Enum


class DayCount(str, Enum):
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360 = "30/360"  # ISDA 30/360 "Bond Basis"
    THIRTY_E_360 = "30E/360"  # Eurobond basis
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"

    @classmethod
    def parse(cls, value: str | "DayCount") -> "DayCount":
        if isinstance(value, DayCount):
            return value
        key = value.strip().upper().replace(" ", "")
        aliases = {
            "ACT/365": cls.ACT_365F,
            "ACT/365F": cls.ACT_365F,
            "ACT/365FIXED": cls.ACT_365F,
            "ACT/360": cls.ACT_360,
            "30/360": cls.THIRTY_360,
            "30/360US": cls.THIRTY_360,
            "BONDBASIS": cls.THIRTY_360,
            "30E/360": cls.THIRTY_E_360,
            "ACT/ACT": cls.ACT_ACT_ICMA,
            "ACT/ACT-ICMA": cls.ACT_ACT_ICMA,
            "ACT/ACT-ISDA": cls.ACT_ACT_ISDA,
        }
        if key not in aliases:
            raise ValueError(f"unsupported day-count convention: {value!r}")
        return aliases[key]


def _days_30_360(d1: date, d2: date, european: bool) -> int:
    y1, m1, dd1 = d1.year, d1.month, d1.day
    y2, m2, dd2 = d2.year, d2.month, d2.day
    if european:
        dd1 = min(dd1, 30)
        dd2 = min(dd2, 30)
    else:
        if dd1 == 31:
            dd1 = 30
        if dd2 == 31 and dd1 >= 30:
            dd2 = 30
    return 360 * (y2 - y1) + 30 * (m2 - m1) + (dd2 - dd1)


def _act_act_isda(d1: date, d2: date) -> float:
    if d1 == d2:
        return 0.0
    if d1.year == d2.year:
        return (d2 - d1).days / (366 if calendar.isleap(d1.year) else 365)
    first = (date(d1.year + 1, 1, 1) - d1).days / (366 if calendar.isleap(d1.year) else 365)
    last = (d2 - date(d2.year, 1, 1)).days / (366 if calendar.isleap(d2.year) else 365)
    return first + (d2.year - d1.year - 1) + last


def year_fraction(
    start: date,
    end: date,
    convention: DayCount | str,
    *,
    period_start: date | None = None,
    period_end: date | None = None,
    frequency: int | None = None,
) -> float:
    """Year fraction between ``start`` and ``end`` (end may precede start -> negative)."""
    dc = DayCount.parse(convention)
    if end < start:
        return -year_fraction(
            end, start, dc, period_start=period_start, period_end=period_end, frequency=frequency
        )
    if dc is DayCount.ACT_365F:
        return (end - start).days / 365.0
    if dc is DayCount.ACT_360:
        return (end - start).days / 360.0
    if dc is DayCount.THIRTY_360:
        return _days_30_360(start, end, european=False) / 360.0
    if dc is DayCount.THIRTY_E_360:
        return _days_30_360(start, end, european=True) / 360.0
    if dc is DayCount.ACT_ACT_ISDA:
        return _act_act_isda(start, end)
    # ACT/ACT ICMA: fraction of the reference coupon period, scaled by 1/frequency.
    if period_start is None or period_end is None or not frequency:
        raise ValueError("ACT/ACT-ICMA requires period_start, period_end and frequency")
    period_days = (period_end - period_start).days
    if period_days <= 0:
        raise ValueError("reference period must have positive length")
    return (end - start).days / (frequency * period_days)
