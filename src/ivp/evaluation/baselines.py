"""Industry baselines, computed strictly causally.

* **Matrix pricing**: the standard approach for valuing non-traded Indian
  corporate bonds. The bond inherits the median spread of recent prints in the
  same (rating notch, tenor bucket) cell, falling back to coarser cells.
* **Last-traded spread**: carry the bond's own last observed spread forward
  (falls back to matrix if the bond never traded). Stale by construction.
"""

from __future__ import annotations

from collections import defaultdict, deque

import numpy as np

from ivp.model.systematic import group_of_notch

_TENOR_EDGES = np.array([1.0, 3.0, 5.0, 10.0])
WINDOW_DAYS = 28


def tenor_bucket(tau: float) -> int:
    return int(np.searchsorted(_TENOR_EDGES, tau, side="right"))


class MatrixPricer:
    def __init__(self, window_days: int = WINDOW_DAYS) -> None:
        self.window = window_days
        self.cells: dict[tuple, deque] = defaultdict(deque)

    def _keys(self, notch: int, tau: float) -> list[tuple]:
        b = tenor_bucket(tau)
        return [("n", notch, b), ("g", int(group_of_notch(notch)), b), ("n", notch), ("all",)]

    def add(self, t_ord: int, notch: int, tau: float, x: float) -> None:
        for k in self._keys(notch, tau):
            self.cells[k].append((t_ord, x))

    def predict(self, t_ord: int, notch: int, tau: float, min_obs: int = 3) -> float:
        for k in self._keys(notch, tau):
            dq = self.cells.get(k)
            if not dq:
                continue
            while dq and dq[0][0] < t_ord - self.window:
                dq.popleft()
            if len(dq) >= min_obs:
                return float(np.median([x for _, x in dq]))
        return float("nan")


class LastSpread:
    def __init__(self) -> None:
        self.last: dict[str, float] = {}

    def add(self, isin: str, x: float) -> None:
        self.last[isin] = x

    def predict(self, isin: str) -> float:
        return self.last.get(isin, float("nan"))
