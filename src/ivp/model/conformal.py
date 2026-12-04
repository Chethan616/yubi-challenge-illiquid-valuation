"""Distribution-free calibration of prediction intervals.

The state-space model gives every quote a *shape* of uncertainty (mu, sigma):
staleness, issuer information and noise all enter sigma. Whether sigma is the
right *scale*, given misspecification (fat tails, jumps, regime shifts), is
left to conformal calibration of the normalised score  s = |x - mu| / sigma.

* ``SplitConformal``: frozen calibration set. Finite-sample marginal coverage
  >= 1 - alpha under exchangeability (Vovk et al.). Used as a baseline: it
  breaks when a regime shift violates exchangeability.
* ``MondrianACI``: Adaptive Conformal Inference (Gibbs & Candes, 2021), run
  separately per Mondrian category (here: staleness bucket). For *any* score
  sequence, adversarial ones included, the long-run miscoverage in each
  category satisfies

      | (1/T) sum_t err_t - alpha |  <=  (max(alpha_1, 1 - alpha_1) + gamma) / (gamma T)

  This is a deterministic guarantee. ``tests/invariants`` checks it on
  adversarially constructed sequences.
"""

from __future__ import annotations

import bisect
import math
from collections import deque

import numpy as np
from scipy.special import ndtri


def _rank_quantile(sorted_scores, alpha: np.ndarray) -> np.ndarray:
    n = len(sorted_scores)
    out = np.empty(alpha.shape)
    for i, a in enumerate(alpha):
        if a >= 1.0:
            out[i] = 0.0
        elif a <= 0.0 or n == 0:
            out[i] = np.inf
        else:
            k = math.ceil((n + 1) * (1.0 - a))
            out[i] = np.inf if k > n else sorted_scores[max(k, 1) - 1]
    return out


def conformal_quantile(scores: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Finite-sample conformal quantile: the ceil((n+1)(1-alpha))-th smallest score.
    Returns +inf when that rank exceeds n (not enough data for the level) and 0 when
    alpha >= 1 (the empty interval)."""
    s = np.sort(np.asarray(scores, dtype=float))
    return _rank_quantile(s, np.atleast_1d(np.asarray(alpha, dtype=float)))


class SortedWindow:
    """Sliding window of the last ``maxlen`` scores kept in sorted order, so a conformal
    quantile is an O(1) index instead of an O(n log n) sort per prediction."""

    __slots__ = ("fifo", "sorted", "maxlen")

    def __init__(self, maxlen: int) -> None:
        self.fifo: deque = deque()
        self.sorted: list[float] = []
        self.maxlen = maxlen

    def append(self, x: float) -> None:
        self.fifo.append(x)
        bisect.insort(self.sorted, x)
        if len(self.fifo) > self.maxlen:
            old = self.fifo.popleft()
            del self.sorted[bisect.bisect_left(self.sorted, old)]

    def __len__(self) -> int:
        return len(self.fifo)


def aci_bound(alpha1: float, gamma: float, T: int) -> float:
    return (max(alpha1, 1 - alpha1) + gamma) / (gamma * T)


class SplitConformal:
    def __init__(self, levels: np.ndarray, n_calib: int) -> None:
        self.levels = np.asarray(levels, dtype=float)
        self.n_calib = n_calib
        self.scores: list[float] = []
        self.q: np.ndarray | None = None

    def multipliers(self) -> np.ndarray:
        if self.q is not None:
            return self.q
        return ndtri(0.5 + self.levels / 2)  # before calibration: Gaussian

    def update(self, score: float) -> None:
        if self.q is None:
            self.scores.append(score)
            if len(self.scores) >= self.n_calib:
                self.q = conformal_quantile(np.array(self.scores), 1 - self.levels)


class MondrianACI:
    """Adaptive conformal inference, one independent controller per category and level."""

    def __init__(
        self,
        levels: np.ndarray,
        n_categories: int,
        gamma: float = 0.005,
        window: int = 1000,
        min_scores: int = 30,
    ) -> None:
        self.levels = np.asarray(levels, dtype=float)
        self.target_alpha = 1.0 - self.levels
        self.gamma = gamma
        self.min_scores = min_scores
        self.alpha_t = np.tile(self.target_alpha, (n_categories, 1))
        self.scores = [SortedWindow(window) for _ in range(n_categories)]
        self.pooled = SortedWindow(window)
        self.errors = [[] for _ in range(n_categories)]  # per-category miss indicators

    def raw_multipliers(self, cat: int) -> np.ndarray:
        """Per-level score thresholds exactly as the ACI recursion prescribes."""
        a = self.alpha_t[cat]
        local = self.scores[cat]
        if len(local) >= self.min_scores:
            q = _rank_quantile(local.sorted, a)
        elif len(self.pooled) >= self.min_scores:
            q = _rank_quantile(self.pooled.sorted, a)
        else:
            q = np.where(a <= 0, np.inf, ndtri(1 - np.clip(a, 1e-12, 1.0) / 2))
        # alpha_t >= 1 prescribes the *empty* set (always a miss); -inf encodes that exactly,
        # which the long-run guarantee's proof relies on.
        return np.where(a >= 1, -np.inf, q)

    def nest(self, q: np.ndarray) -> np.ndarray:
        """Monotone rearrangement so a higher level is never narrower. It only *widens*
        intervals, so reported coverage >= the ACI-guaranteed coverage of the raw ones."""
        order = np.argsort(self.levels)
        out = np.empty_like(q)
        out[order] = np.maximum.accumulate(np.maximum(q, 0.0)[order])
        return out

    def multipliers(self, cat: int) -> tuple[np.ndarray, np.ndarray]:
        raw = self.raw_multipliers(cat)
        return raw, self.nest(raw)

    def update(self, cat: int, score: float, q_raw: np.ndarray) -> np.ndarray:
        """Feed back the realised score. ``q_raw`` must be the *raw* thresholds that were
        in force when the prediction was made (the guarantee is about those)."""
        err = (score > q_raw).astype(float)
        self.alpha_t[cat] += self.gamma * (self.target_alpha - err)
        self.scores[cat].append(score)
        self.pooled.append(score)
        self.errors[cat].append(err)
        return err
