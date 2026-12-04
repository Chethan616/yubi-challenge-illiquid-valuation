"""Price/yield/spread conversions and risk measures.

All prices are per 100 face. Two discounting views are provided:

* **Curve + Z-spread** (used by the valuation model): every cash flow is discounted
  on the risk-free zero curve shifted by a constant continuously-compounded spread,
  ``DF(t) = exp(-(r(t) + z) t)``.  This is the spread the model learns.
* **Yield to maturity**: ``street`` compounds at the coupon frequency; ``xirr``
  is annual compounding on ACT/365 time, the convention SEBI mandates for
  Indian corporate bond yield disclosure.
"""

from __future__ import annotations

from datetime import date
from typing import Callable, Literal

import numpy as np
from scipy.optimize import brentq

from .bond import Bond

ZeroCurve = Callable[[np.ndarray], np.ndarray]  # t (years) -> continuously-compounded zero rate
YieldConvention = Literal["street", "xirr"]


# --------------------------------------------------------------------------- curve / z-spread
def dirty_price_from_zspread(
    bond: Bond, settle: date, curve: ZeroCurve, z: float | np.ndarray
) -> float | np.ndarray:
    """Dirty price; ``z`` may be an array (vectorised over spreads)."""
    t, cf = bond.future_cashflows(settle)
    base = cf * np.exp(-curve(t) * t)  # risk-free PV of each flow
    z_arr = np.asarray(z, dtype=float)
    pv = np.exp(-np.multiply.outer(z_arr, t)) @ base
    return float(pv) if pv.ndim == 0 else pv


def clean_price_from_zspread(
    bond: Bond, settle: date, curve: ZeroCurve, z: float | np.ndarray
) -> float | np.ndarray:
    return dirty_price_from_zspread(bond, settle, curve, z) - bond.accrued_interest(settle)


def zspread_from_clean_price(
    bond: Bond, settle: date, curve: ZeroCurve, clean_price: float, *, tol: float = 1e-12
) -> float:
    """Invert the curve pricer. Newton on a strictly convex, decreasing function, with a
    bracketed Brent fallback so that pathological inputs can never diverge."""
    if not np.isfinite(clean_price) or clean_price <= 0:
        raise ValueError(f"clean price must be positive and finite, got {clean_price}")
    t, cf = bond.future_cashflows(settle)
    base = cf * np.exp(-curve(t) * t)
    target = clean_price + bond.accrued_interest(settle)

    z = 0.0
    for _ in range(50):
        w = base * np.exp(-z * t)
        f = w.sum() - target
        fp = -(w * t).sum()
        if fp == 0.0:
            break
        step = f / fp
        z_new = z - step
        if not np.isfinite(z_new) or abs(z_new) > 5.0:
            break
        z = z_new
        if abs(step) < tol:
            return float(z)

    def g(x: float) -> float:
        return float((base * np.exp(-x * t)).sum() - target)

    lo, hi = -0.5, 5.0
    if g(lo) * g(hi) > 0:
        raise ValueError(f"{bond.isin}: price {clean_price} not attainable by any spread in [-50%, 500%]")
    return float(brentq(g, lo, hi, xtol=tol, maxiter=500))


# --------------------------------------------------------------------------- yield to maturity
def _discount_exponents(bond: Bond, t: np.ndarray, convention: YieldConvention) -> tuple[np.ndarray, int]:
    m = bond.frequency if convention == "street" else 1
    return t * m, m


def dirty_price_from_yield(
    bond: Bond, settle: date, y: float, convention: YieldConvention = "street"
) -> float:
    t, cf = bond.future_cashflows(settle)
    n, m = _discount_exponents(bond, t, convention)
    base = 1.0 + y / m
    if base <= 0:
        raise ValueError("yield implies non-positive discount base")
    return float((cf * base ** (-n)).sum())


def clean_price_from_yield(
    bond: Bond, settle: date, y: float, convention: YieldConvention = "street"
) -> float:
    return dirty_price_from_yield(bond, settle, y, convention) - bond.accrued_interest(settle)


def yield_from_clean_price(
    bond: Bond, settle: date, clean_price: float, convention: YieldConvention = "street"
) -> float:
    target = clean_price + bond.accrued_interest(settle)
    t, cf = bond.future_cashflows(settle)
    n, m = _discount_exponents(bond, t, convention)

    def f(y: float) -> float:
        return float((cf * (1.0 + y / m) ** (-n)).sum() - target)

    lo = -0.5  # yields below -50% are not economically meaningful; keeps powers finite
    hi = 10.0
    if f(lo) * f(hi) > 0:
        raise ValueError(f"{bond.isin}: no yield reproduces clean price {clean_price}")
    return float(brentq(f, lo, hi, xtol=1e-14, maxiter=500))


def risk_measures(
    bond: Bond, settle: date, y: float, convention: YieldConvention = "street"
) -> dict[str, float]:
    """Analytic Macaulay/modified duration, convexity and DV01 (per 100 face, per 1bp)."""
    t, cf = bond.future_cashflows(settle)
    n, m = _discount_exponents(bond, t, convention)
    base = 1.0 + y / m
    pv = cf * base ** (-n)
    price = pv.sum()
    macaulay = float((pv * t).sum() / price)
    modified = macaulay / base
    # d2P/dy2 = sum cf * n (n+1) / m^2 * base^-(n+2)
    convexity = float((cf * n * (n + 1) * base ** (-n - 2)).sum() / (m * m) / price)
    return {
        "dirty_price": float(price),
        "macaulay_duration": macaulay,
        "modified_duration": float(modified),
        "convexity": convexity,
        "dv01": float(modified * price * 1e-4),
    }
