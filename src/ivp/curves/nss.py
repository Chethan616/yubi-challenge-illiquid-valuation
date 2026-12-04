"""Nelson-Siegel-Svensson risk-free zero curve.

r(t) = b0 + b1 * L1(t/τ1) + b2 * (L1(t/τ1) - e^{-t/τ1}) + b3 * (L1(t/τ2) - e^{-t/τ2}),
L1(x) = (1 - e^{-x}) / x.

The model is *linear* in (b0..b3) once (τ1, τ2) are fixed, so we profile the
non-linear decay parameters over a fixed grid and solve a ridge-stabilised
least-squares problem for the betas. This is deterministic (no random restarts,
no local minima in the inner problem) and costs ~1 ms per curve.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_TAU1_GRID = np.array([0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0])
_TAU2_GRID = np.array([3.0, 5.0, 7.0, 10.0, 15.0])
_RIDGE = 1e-8


def _l1(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    nz = np.abs(x) > 1e-10
    out[nz] = -np.expm1(-x[nz]) / x[nz]
    return out


def _design(t: np.ndarray, tau1: float, tau2: float) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    x1, x2 = t / tau1, t / tau2
    l1, l2 = _l1(x1), _l1(x2)
    return np.column_stack([np.ones_like(t), l1, l1 - np.exp(-x1), l2 - np.exp(-x2)])


@dataclass(frozen=True)
class NSSCurve:
    betas: tuple[float, float, float, float]
    tau1: float
    tau2: float
    rmse: float = 0.0

    def __call__(self, t: np.ndarray | float) -> np.ndarray:
        t_arr = np.atleast_1d(np.asarray(t, dtype=float))
        r = _design(np.maximum(t_arr, 0.0), self.tau1, self.tau2) @ np.asarray(self.betas)
        return r if np.ndim(t) else r[0]

    def discount_factor(self, t: np.ndarray | float) -> np.ndarray:
        return np.exp(-self(t) * np.asarray(t, dtype=float))

    @classmethod
    def fit(cls, tenors: np.ndarray, zero_rates: np.ndarray) -> "NSSCurve":
        t = np.asarray(tenors, dtype=float)
        y = np.asarray(zero_rates, dtype=float)
        if t.shape != y.shape or t.size < 4:
            raise ValueError("NSS fit needs >= 4 (tenor, rate) points of equal length")
        if np.any(t <= 0) or not np.all(np.isfinite(y)):
            raise ValueError("tenors must be > 0 and rates finite")
        best: tuple[float, np.ndarray, float, float] | None = None
        for tau1 in _TAU1_GRID:
            for tau2 in _TAU2_GRID:
                if tau2 <= tau1:
                    continue
                X = _design(t, tau1, tau2)
                beta = np.linalg.solve(X.T @ X + _RIDGE * np.eye(4), X.T @ y)
                sse = float(((X @ beta - y) ** 2).sum())
                if best is None or sse < best[0] - 1e-18:
                    best = (sse, beta, tau1, tau2)
        assert best is not None
        sse, beta, tau1, tau2 = best
        return cls(tuple(float(b) for b in beta), float(tau1), float(tau2), float(np.sqrt(sse / t.size)))
