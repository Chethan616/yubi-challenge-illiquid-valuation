"""Data-driven estimation of state-space hyperparameters (method of moments).

Nothing is hand-tuned to the simulator. Every variance and half-life is
estimated from the training-window residuals of the static surface, using three
families of moments:

1. **Microstructure noise**: same bond, same day pairs
   E[(r1 - r2)^2] = 2 c0^2 + c1^2 (1/n1 + 1/n2)   -> non-negative least squares
2. **Variograms**: consecutive prints Δ days apart, after removing noise
   same bond:       g_s(Δ) = su^2 (1 - e^{-ku Δ}) + sv^2 (1 - e^{-kv Δ})
   same issuer, other bond: g_c(Δ) = su^2 (1 - e^{-ku Δ}) + sv^2
   level:           E[r^2] - noise = su^2 + sv^2
   -> bounded weighted non-linear least squares
3. **Factor volatility**: weekly differences of the fitted group time effects,
   net of their estimation error.

Moments rather than full MLE, because they are closed-form, fast (<100 ms),
robust to the fat-tailed prints present in OTC data, and easy to audit.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, nnls

from .statespace import Hyperparams

_BINS = np.array([0, 1, 3, 7, 14, 30, 60, 120, 250, 500, 10_000])


def _robust_mask(d: np.ndarray, k: float = 6.0) -> np.ndarray:
    scale = 1.4826 * np.median(np.abs(d)) + 1e-12
    return np.abs(d) <= k * scale


def estimate_noise(resid, day, bond, notional) -> tuple[float, float, int]:
    order = np.lexsort((day, bond))
    r, dd, b, n = resid[order], day[order], bond[order], notional[order]
    same = (b[1:] == b[:-1]) & (dd[1:] == dd[:-1])
    d = (r[1:] - r[:-1])[same]
    inv = (1 / n[1:] + 1 / n[:-1])[same]
    if d.size < 20:
        s = 0.5 * np.std(resid)
        return float(s * 0.3), float(s * 0.3), int(d.size)
    keep = _robust_mask(d)
    A = np.column_stack([np.full(keep.sum(), 2.0), inv[keep]])
    coef, _ = nnls(A, d[keep] ** 2)
    return float(np.sqrt(coef[0])), float(np.sqrt(coef[1])), int(keep.sum())


def _pairs(resid, day, key, notional, other=None):
    """Consecutive pairs in time within ``key`` groups. If ``other`` is given, keep only
    pairs whose ``other`` differs (e.g. different bonds of the same issuer)."""
    order = np.lexsort((day, key))
    r, dd, k, n = resid[order], day[order], key[order], notional[order]
    ok = k[1:] == k[:-1]
    if other is not None:
        o = other[order]
        ok &= o[1:] != o[:-1]
    else:
        ok &= dd[1:] > dd[:-1]
    lag = (dd[1:] - dd[:-1])[ok]
    d = (r[1:] - r[:-1])[ok]
    inv = (1 / n[1:] + 1 / n[:-1])[ok]
    return lag.astype(float), d, inv


def _binned(lag, semi):
    idx = np.digitize(lag, _BINS) - 1
    centers, means, counts = [], [], []
    for b in range(len(_BINS) - 1):
        m = idx == b
        if m.sum() >= 8:
            centers.append(lag[m].mean())
            means.append(semi[m].mean())
            counts.append(m.sum())
    return np.array(centers), np.array(means), np.array(counts, dtype=float)


def estimate(
    resid: np.ndarray,
    day: np.ndarray,  # ordinal days
    bond: np.ndarray,  # int codes
    issuer: np.ndarray,  # int codes
    notional: np.ndarray,
    fe_coef: np.ndarray,  # [n_week, 4]
    fe_counts: np.ndarray,  # [n_week, 4]
) -> tuple[Hyperparams, dict]:
    c0, c1, n_noise = estimate_noise(resid, day, bond, notional)

    def noise2(inv):
        return 2 * c0**2 + c1**2 * inv

    lag_s, d_s, inv_s = _pairs(resid, day, bond, notional)
    lag_c, d_c, inv_c = _pairs(resid, day, issuer, notional, other=bond)
    ks, kc = _robust_mask(d_s), _robust_mask(d_c)
    semi_s = 0.5 * (d_s[ks] ** 2 - noise2(inv_s[ks]))
    semi_c = 0.5 * (d_c[kc] ** 2 - noise2(inv_c[kc]))
    xs, ys, ws = _binned(lag_s[ks], semi_s)
    xc, yc, wc = _binned(lag_c[kc], semi_c)
    lvl_mask = _robust_mask(resid)
    level = float(np.mean(resid[lvl_mask] ** 2) - (c0**2 + np.mean(c1**2 / notional[lvl_mask])))

    def model(p):
        su, hu, sv, hv = p
        ku, kv = np.log(2) / hu, np.log(2) / hv
        out = [np.sqrt(ws) * (su**2 * (1 - np.exp(-ku * xs)) + sv**2 * (1 - np.exp(-kv * xs)) - ys)]
        if xc.size:
            out.append(np.sqrt(wc) * (su**2 * (1 - np.exp(-ku * xc)) + sv**2 - yc))
        out.append(np.array([np.sqrt(max(ws.sum(), 1.0)) * (su**2 + sv**2 - max(level, 1e-6))]))
        return np.concatenate(out)

    p0 = np.array([np.sqrt(max(level, 1e-4) * 0.7), 120.0, np.sqrt(max(level, 1e-4) * 0.3), 30.0])
    lb = np.array([0.005, 3.0, 0.005, 2.0])
    ub = np.array([1.0, 1500.0, 1.0, 1500.0])
    if xs.size >= 2:
        fit = least_squares(model, np.clip(p0, lb, ub), bounds=(lb, ub), loss="soft_l1")
        su, hu, sv, hv = fit.x
    else:
        su, hu, sv, hv = p0
    if hv > hu:  # identification: the bond basis is the faster component by definition
        su, hu, sv, hv = sv, hv, su, hu

    # factor vol from weekly time effects (annualised), net of estimation noise. Only the
    # *non-persistent* residual variance (bond basis + print noise) enters the standard error
    # of a weekly mean: the slow issuer premium is shared by adjacent weeks and cancels in
    # the difference. Using the full residual variance here over-subtracts and collapses
    # the factor volatility to its floor.
    s2 = sv**2 + c0**2 + float(np.mean(c1**2 / notional))
    vols = []
    for g in range(4):
        cnt = fe_counts[:, g]
        ok = (cnt[1:] > 0) & (cnt[:-1] > 0)
        diffs = np.diff(fe_coef[:, g])[ok]
        se2 = (s2 / np.maximum(cnt[1:], 1) + s2 / np.maximum(cnt[:-1], 1))[ok]
        vols.append(np.nan if diffs.size < 4 else max(np.mean(diffs**2) - np.mean(se2), 0.0) * 52.0)
    pooled = np.nanmean(vols) if np.isfinite(np.nanmean(vols)) else 0.01
    factor_vol = tuple(float(np.sqrt(max(v if np.isfinite(v) else pooled, 0.03**2))) for v in vols)

    hp = Hyperparams(
        factor_vol=factor_vol,
        issuer_sd=float(su),
        issuer_halflife=float(hu) / 365.0,
        bond_sd=float(sv),
        bond_halflife=float(hv) / 365.0,
        noise_c0=max(c0, 1e-3),
        noise_c1=max(c1, 1e-3),
    )
    diag = {
        "noise_pairs": n_noise,
        "variogram_same_bond_bins": xs.size,
        "variogram_cross_bond_bins": xc.size,
        "residual_level_var": level,
    }
    return hp, diag
