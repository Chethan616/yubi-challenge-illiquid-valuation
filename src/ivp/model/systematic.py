"""Static (cross-sectional) credit-spread surface.

Target: x = log(Z-spread + S0), the shifted-log spread.

    x_i = c[rating notch]                         monotone in credit quality (PAVA)
        + d_g . log(1 + tau) + e . L1(tau/1.5)    rating-group slope, shared short-end hump
        + sector + seniority (ridge-shrunk)       partial pooling toward zero
        + beta_size . log(issue size / median)
        + w[group, week]                          nuisance time effects (training only)

The weekly group effects soak up market drift *during* the training window so
that the structural coefficients are not biased by it; they are discarded after
fitting because the online market factors take over (both are anchored to the
first training week, so the two are consistent by construction).

Fit: ridge-regularised IRLS with Huber weights (robust to fat-finger prints),
followed by isotonic regression (pool-adjacent-violators) on the notch
coefficients so that a worse rating can never imply a tighter spread.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ivp.data.universe import RATINGS, RATING_GROUPS, SECTORS, SENIORITIES

N_NOTCH, N_GROUP = len(RATINGS), len(RATING_GROUPS)
N_SECTOR, N_SENIOR = len(SECTORS), len(SENIORITIES)
_GROUP_OF_NOTCH = np.array([RATING_GROUPS.index(r.rstrip("+-")) for r in RATINGS])
_TAU_SHORT = 1.5
_HUBER_C = 2.5


def _l1(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.ones_like(x)
    nz = x > 1e-10
    out[nz] = -np.expm1(-x[nz]) / x[nz]
    return out


def group_of_notch(notch: np.ndarray | int) -> np.ndarray | int:
    return _GROUP_OF_NOTCH[notch]


def pava(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted isotonic (non-decreasing) regression, pool-adjacent-violators."""
    blocks: list[list[float]] = []  # [value, weight, length]
    for yi, wi in zip(y, w):
        blocks.append([float(yi), float(wi), 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            wt = w1 + w2
            blocks.append([(v1 * w1 + v2 * w2) / wt if wt > 0 else (v1 + v2) / 2, wt, n1 + n2])
    return np.concatenate([[v] * n for v, _, n in blocks])


@dataclass
class SpreadSurface:
    notch: np.ndarray = field(default_factory=lambda: np.zeros(N_NOTCH))
    tenor_log: np.ndarray = field(default_factory=lambda: np.zeros(N_GROUP))
    tenor_short: float = 0.0
    sector: np.ndarray = field(default_factory=lambda: np.zeros(N_SECTOR))
    seniority: np.ndarray = field(default_factory=lambda: np.zeros(N_SENIOR))
    size: float = 0.0
    size_ref: float = 300.0
    resid_scale: float = 0.1
    n_obs: int = 0
    notch_obs: np.ndarray = field(default_factory=lambda: np.zeros(N_NOTCH, dtype=int))

    # ------------------------------------------------------------------ evaluation
    def components(self, notch, tau, sector, seniority, size_cr) -> dict[str, np.ndarray]:
        notch = np.asarray(notch, dtype=int)
        g = _GROUP_OF_NOTCH[notch]
        tau = np.maximum(np.asarray(tau, dtype=float), 0.0)
        return {
            "rating": self.notch[notch],
            "tenor": self.tenor_log[g] * np.log1p(tau) + self.tenor_short * _l1(tau / _TAU_SHORT),
            "sector": self.sector[np.asarray(sector, dtype=int)],
            "seniority": self.seniority[np.asarray(seniority, dtype=int)],
            "size": self.size * np.log(np.asarray(size_cr, dtype=float) / self.size_ref),
        }

    def mean(self, notch, tau, sector, seniority, size_cr) -> np.ndarray:
        return sum(self.components(notch, tau, sector, seniority, size_cr).values())

    # ------------------------------------------------------------------ fitting
    @classmethod
    def fit(
        cls,
        x: np.ndarray,
        notch: np.ndarray,
        tau: np.ndarray,
        sector: np.ndarray,
        seniority: np.ndarray,
        size_cr: np.ndarray,
        week: np.ndarray,
        *,
        sector_ridge: float = 2.0,
        time_ridge: float = 0.05,
        irls_iter: int = 5,
    ) -> tuple["SpreadSurface", np.ndarray, np.ndarray]:
        """Returns (surface, residuals incl. time effects, fitted weekly group effects [n_week, N_GROUP])."""
        n = x.size
        if n < 50:
            raise ValueError(f"need at least 50 training trades to fit the spread surface, got {n}")
        notch = notch.astype(int)
        g = _GROUP_OF_NOTCH[notch]
        tau = np.maximum(tau, 0.0)
        size_ref = float(np.median(size_cr))
        n_week = int(week.max()) + 1

        cols, pen = [], []

        def add(block: np.ndarray, lam: float) -> slice:
            start = sum(c.shape[1] for c in cols)
            cols.append(block)
            pen.extend([lam] * block.shape[1])
            return slice(start, start + block.shape[1])

        s_notch = add(np.eye(N_NOTCH)[notch], 1e-6)
        s_tlog = add(np.eye(N_GROUP)[g] * np.log1p(tau)[:, None], 1e-4)
        s_tsh = add(_l1(tau / _TAU_SHORT)[:, None], 1e-4)
        s_sec = add(np.eye(N_SECTOR)[sector], sector_ridge)
        s_sen = add(np.eye(N_SENIOR)[seniority], sector_ridge)
        s_size = add(np.log(size_cr / size_ref)[:, None], 1e-4)
        # weekly x group fixed effects, week 0 dropped (anchor)
        fe = np.zeros((n, n_week * N_GROUP))
        fe[np.arange(n), week * N_GROUP + g] = 1.0
        fe = fe[:, N_GROUP:]
        s_fe = add(fe, time_ridge)
        X = np.hstack(cols)
        P = np.diag(pen)

        w = np.ones(n)
        beta = np.zeros(X.shape[1])
        for _ in range(irls_iter):
            Xw = X * w[:, None]
            beta = np.linalg.solve(X.T @ Xw + P, Xw.T @ x)
            r = x - X @ beta
            scale = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
            u = np.abs(r) / scale
            w = np.where(u <= _HUBER_C, 1.0, _HUBER_C / u)

        counts = np.bincount(notch, minlength=N_NOTCH)
        raw = beta[s_notch]
        notch_coef = _fill_and_isotonise(raw, counts)

        fe_coef = np.zeros((n_week, N_GROUP))
        fe_coef.flat[N_GROUP:] = beta[s_fe]
        resid = x - X @ beta
        surf = cls(
            notch=notch_coef,
            tenor_log=beta[s_tlog].copy(),
            tenor_short=float(beta[s_tsh][0]),
            sector=beta[s_sec].copy(),
            seniority=beta[s_sen].copy(),
            size=float(beta[s_size][0]),
            size_ref=size_ref,
            resid_scale=float(1.4826 * np.median(np.abs(resid))),
            n_obs=n,
            notch_obs=counts,
        )
        # residual against the *final* (isotonised) surface + time effects
        resid = x - surf.mean(notch, tau, sector, seniority, size_cr) - fe_coef[week, g]
        return surf, resid, fe_coef


def _fill_and_isotonise(raw: np.ndarray, counts: np.ndarray) -> np.ndarray:
    seen = counts > 0
    if not seen.any():
        raise ValueError("no rated observations")
    idx = np.arange(raw.size)
    iso = raw.copy()
    iso[seen] = pava(raw[seen], counts[seen].astype(float))
    if seen.sum() == 1:
        step = 0.25  # one observed notch: fall back to a typical notch step in log-spread
    else:
        obs_idx = idx[seen]
        step = max((iso[obs_idx[-1]] - iso[obs_idx[0]]) / (obs_idx[-1] - obs_idx[0]), 0.05)
    out = np.interp(idx, idx[seen], iso[seen])
    first, last = idx[seen][0], idx[seen][-1]
    out[:first] = iso[first] - step * (first - idx[:first])
    out[last + 1 :] = iso[last] + step * (idx[last + 1 :] - last)
    return np.maximum.accumulate(out)
