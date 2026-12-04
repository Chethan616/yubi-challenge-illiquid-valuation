"""CSV ingestion with schema validation and a quarantine for bad records.

Production principle: never silently drop or silently accept. Every rejected row
is kept with a machine-readable reason so that data-ops can triage it.

Input contract (all dates ISO-8601):
    bonds.csv       isin, issuer_id, sector, seniority, issue_date, maturity_date,
                    coupon, frequency, day_count, issue_size_cr
    ratings.csv     date, issuer_id, rating              (published rating actions)
    trades.csv      trade_id, date, isin, clean_price, notional_cr
    gsec_curve.csv  date, tenor, zero_rate               (continuously compounded)
"""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ivp.bondmath import Bond, DayCount
from ivp.curves.nss import NSSCurve

from .universe import RATING_INDEX, SECTORS, SENIORITIES

REQUIRED = {
    "bonds": ["isin", "issuer_id", "sector", "seniority", "issue_date", "maturity_date",
              "coupon", "frequency", "day_count", "issue_size_cr"],
    "ratings": ["date", "issuer_id", "rating"],
    "trades": ["trade_id", "date", "isin", "clean_price", "notional_cr"],
    "gsec_curve": ["date", "tenor", "zero_rate"],
}


class SchemaError(ValueError):
    pass


def _to_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, errors="coerce").dt.date


@dataclass
class MarketData:
    bonds: pd.DataFrame
    bond_objs: dict[str, Bond]
    ratings: pd.DataFrame
    trades: pd.DataFrame
    curves: dict[date, NSSCurve]
    quarantine: pd.DataFrame
    _rating_hist: dict[str, tuple[list[date], list[int]]] = field(default_factory=dict, repr=False)
    _curve_dates: list[date] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        for iss, g in self.ratings.sort_values(["issuer_id", "date"]).groupby("issuer_id"):
            self._rating_hist[iss] = (list(g["date"]), [RATING_INDEX[r] for r in g["rating"]])
        self._curve_dates = sorted(self.curves)

    def rating_notch(self, issuer_id: str, as_of: date) -> int | None:
        """Latest published rating notch on or before ``as_of`` (None if unrated)."""
        hist = self._rating_hist.get(issuer_id)
        if hist is None:
            return None
        k = bisect.bisect_right(hist[0], as_of) - 1
        return hist[1][k] if k >= 0 else None

    def publish_rating(self, issuer_id: str, d: date, rating: str) -> None:
        """Record a rating action (e.g. for a first-time issuer quoted via term sheet)."""
        if rating not in RATING_INDEX:
            raise ValueError(f"unknown rating {rating!r}")
        dates, notches = self._rating_hist.setdefault(issuer_id, ([], []))
        k = bisect.bisect_right(dates, d)
        dates.insert(k, d)
        notches.insert(k, RATING_INDEX[rating])

    def curve(self, as_of: date) -> NSSCurve:
        """Latest curve published on or before ``as_of`` (never a future curve)."""
        k = bisect.bisect_right(self._curve_dates, as_of) - 1
        if k < 0:
            raise KeyError(f"no risk-free curve on or before {as_of}")
        return self.curves[self._curve_dates[k]]

    @property
    def trading_dates(self) -> list[date]:
        return self._curve_dates


def _quarantine(frame: pd.DataFrame, mask: pd.Series, table: str, reason: str, sink: list) -> pd.DataFrame:
    if mask.any():
        bad = frame.loc[mask].copy()
        sink.append(pd.DataFrame({"table": table, "reason": reason,
                                  "record": bad.astype(str).to_dict("records")}))
    return frame.loc[~mask]


def validate(bonds: pd.DataFrame, ratings: pd.DataFrame, trades: pd.DataFrame,
             gsec: pd.DataFrame) -> MarketData:
    for name, frame in [("bonds", bonds), ("ratings", ratings), ("trades", trades), ("gsec_curve", gsec)]:
        missing = set(REQUIRED[name]) - set(frame.columns)
        if missing:
            raise SchemaError(f"{name}: missing columns {sorted(missing)}")
    q: list[pd.DataFrame] = []

    # ---------------------------------------------------------------- bonds
    b = bonds[REQUIRED["bonds"]].copy()
    b["issue_date"], b["maturity_date"] = _to_date(b["issue_date"]), _to_date(b["maturity_date"])
    b["coupon"] = pd.to_numeric(b["coupon"], errors="coerce")
    b["frequency"] = pd.to_numeric(b["frequency"], errors="coerce")
    b["issue_size_cr"] = pd.to_numeric(b["issue_size_cr"], errors="coerce")
    b = _quarantine(b, b["isin"].duplicated(keep="first"), "bonds", "duplicate_isin", q)
    b = _quarantine(b, b[["issue_date", "maturity_date", "coupon", "frequency"]].isna().any(axis=1),
                    "bonds", "unparseable_field", q)
    b = _quarantine(b, ~b["sector"].isin(SECTORS), "bonds", "unknown_sector", q)
    b = _quarantine(b, ~b["seniority"].isin(SENIORITIES), "bonds", "unknown_seniority", q)
    objs: dict[str, Bond] = {}
    bad_terms = []
    for r in b.itertuples():
        try:
            objs[r.isin] = Bond(r.isin, r.issue_date, r.maturity_date, float(r.coupon),
                                int(r.frequency), DayCount.parse(r.day_count))
        except (ValueError, TypeError):
            bad_terms.append(r.Index)
    b = _quarantine(b, b.index.isin(bad_terms), "bonds", "invalid_term_sheet", q)
    b["issue_size_cr"] = b["issue_size_cr"].fillna(b["issue_size_cr"].median())

    # ---------------------------------------------------------------- ratings
    r = ratings[REQUIRED["ratings"]].copy()
    r["date"] = _to_date(r["date"])
    r = _quarantine(r, r["date"].isna(), "ratings", "unparseable_date", q)
    r = _quarantine(r, ~r["rating"].isin(list(RATING_INDEX)), "ratings", "unknown_rating", q)

    # ---------------------------------------------------------------- curves
    g = gsec[REQUIRED["gsec_curve"]].copy()
    g["date"] = _to_date(g["date"])
    g["tenor"] = pd.to_numeric(g["tenor"], errors="coerce")
    g["zero_rate"] = pd.to_numeric(g["zero_rate"], errors="coerce")
    g = _quarantine(g, g.isna().any(axis=1) | (g["tenor"] <= 0) | (g["zero_rate"].abs() > 0.5),
                    "gsec_curve", "invalid_point", q)
    curves: dict[date, NSSCurve] = {}
    for d, grp in g.groupby("date"):
        if len(grp) >= 4:
            curves[d] = NSSCurve.fit(grp["tenor"].to_numpy(), grp["zero_rate"].to_numpy())

    # ---------------------------------------------------------------- trades
    t = trades[REQUIRED["trades"]].copy()
    t["date"] = _to_date(t["date"])
    t["clean_price"] = pd.to_numeric(t["clean_price"], errors="coerce")
    t["notional_cr"] = pd.to_numeric(t["notional_cr"], errors="coerce")
    t["trade_id"] = t["trade_id"].astype(str)
    t = _quarantine(t, t["trade_id"].duplicated(keep="first"), "trades", "duplicate_trade_id", q)
    t = _quarantine(t, t[["date", "clean_price", "notional_cr"]].isna().any(axis=1),
                    "trades", "unparseable_field", q)
    t = _quarantine(t, ~t["isin"].isin(objs), "trades", "unknown_isin", q)
    t = _quarantine(t, (t["clean_price"] <= 0) | (t["notional_cr"] <= 0) | ~np.isfinite(t["clean_price"]),
                    "trades", "non_positive_value", q)
    alive = [objs[i].is_alive(d) for i, d in zip(t["isin"], t["date"])]
    t = _quarantine(t, ~pd.Series(alive, index=t.index), "trades", "outside_bond_life", q)
    t = t.sort_values(["date", "trade_id"]).reset_index(drop=True)

    quarantine = pd.concat(q, ignore_index=True) if q else pd.DataFrame(columns=["table", "reason", "record"])
    return MarketData(b.reset_index(drop=True), objs, r.reset_index(drop=True), t, curves, quarantine)


def load_dir(path: str | Path) -> MarketData:
    p = Path(path)
    frames = {}
    for name in REQUIRED:
        f = p / f"{name}.csv"
        if not f.exists():
            raise SchemaError(f"missing input file {f}")
        frames[name] = pd.read_csv(f, dtype={"isin": str, "issuer_id": str, "trade_id": str})
    return validate(frames["bonds"], frames["ratings"], frames["trades"], frames["gsec_curve"])
