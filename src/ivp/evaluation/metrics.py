"""Scoring rules and statistical tests."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def interval_score(y, lo, hi, alpha: float) -> np.ndarray:
    """Winkler / Gneiting-Raftery interval score (lower is better, proper)."""
    y, lo, hi = map(np.asarray, (y, lo, hi))
    return (hi - lo) + (2 / alpha) * np.maximum(lo - y, 0) + (2 / alpha) * np.maximum(y - hi, 0)


def crps_gaussian(y, mu, sigma) -> np.ndarray:
    z = (np.asarray(y) - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def block_bootstrap_ci(values: np.ndarray, blocks: np.ndarray, n_boot: int = 500,
                       level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """CI for the mean of ``values`` resampling whole blocks (e.g. trading days), which
    preserves the within-day dependence that a naive binomial CI would ignore."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=uniq.size)
    counts = np.bincount(inv, minlength=uniq.size).astype(float)
    idx = rng.integers(0, uniq.size, size=(n_boot, uniq.size))
    stats = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    a = (1 - level) / 2
    return float(np.quantile(stats, a)), float(np.quantile(stats, 1 - a))


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, blocks: np.ndarray, lag: int = 5) -> dict:
    """DM test on daily-averaged loss differentials with Newey-West variance.
    Negative statistic => model A has lower loss."""
    uniq, inv = np.unique(blocks, return_inverse=True)
    d = np.bincount(inv, weights=loss_a - loss_b) / np.bincount(inv)
    n = d.size
    dc = d - d.mean()
    gamma0 = dc @ dc / n
    lrv = gamma0
    for k in range(1, min(lag, n - 1) + 1):
        w = 1 - k / (lag + 1)
        lrv += 2 * w * (dc[k:] @ dc[:-k]) / n
    stat = d.mean() / np.sqrt(max(lrv, 1e-18) / n)
    return {"mean_diff": float(d.mean()), "dm_stat": float(stat), "p_value": float(2 * norm.sf(abs(stat))), "days": int(n)}


def calibration_table(scores: np.ndarray, levels: np.ndarray) -> list[dict]:
    """Empirical coverage of a Gaussian interval at each nominal level."""
    return [{"level": float(l), "coverage": float(np.mean(scores <= norm.ppf(0.5 + l / 2)))} for l in levels]
