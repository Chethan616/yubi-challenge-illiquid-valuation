"""Latent-state dynamics: rating-group market factors and per-issuer OU states.

Residual spread (after the static surface) for bond j of issuer I in rating group g:

    y_j(t) = a_g(t) + u_I(t) + v_j(t) + eps,    eps ~ N(0, c0^2 + c1^2 / notional)

    a_g : random walk (market-wide repricing of a rating bucket)
    u_I : Ornstein-Uhlenbeck issuer premium     (mean-reverts to the surface)
    v_j : Ornstein-Uhlenbeck bond basis          (faster mean reversion)

OU transition over dt years: m <- phi m, P <- phi P phi + sd^2 (1 - phi^2), phi = exp(-kappa dt).
This is what makes stale quotes honest. As time since the last informative
print grows, the bond-specific mean decays towards the comparables-implied level
and its variance rises toward the stationary variance. Market moves keep flowing
in through a_g, which every trade in the rating bucket updates.

Each issuer's state is independent, so issuers can be sharded across workers.
The only shared state is 4 scalars (a_g).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Hyperparams:
    factor_vol: tuple[float, float, float, float]  # per sqrt(year), by rating group
    issuer_sd: float
    issuer_halflife: float  # years
    bond_sd: float
    bond_halflife: float  # years
    noise_c0: float
    noise_c1: float  # noise var = c0^2 + c1^2 / notional_cr
    clip: float = 3.5  # innovation clip in std-devs (bounded influence)

    @property
    def kappa_u(self) -> float:
        return float(np.log(2.0) / self.issuer_halflife)

    @property
    def kappa_v(self) -> float:
        return float(np.log(2.0) / self.bond_halflife)

    def noise_var(self, notional_cr: float) -> float:
        return self.noise_c0**2 + self.noise_c1**2 / max(notional_cr, 1e-3)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["factor_vol"] = list(self.factor_vol)
        return d


class FactorBank:
    def __init__(self, hp: Hyperparams, start_ord: int) -> None:
        self.vol2 = np.asarray(hp.factor_vol, dtype=float) ** 2
        self.mean = np.zeros(4)
        self.var = np.full(4, 1e-6)
        self.last = np.full(4, start_ord, dtype=np.int64)

    def predicted(self, g: int, t_ord: int) -> tuple[float, float]:
        dt = max(t_ord - int(self.last[g]), 0) / 365.0
        return float(self.mean[g]), float(self.var[g] + self.vol2[g] * dt)

    def advance(self, g: int, t_ord: int) -> None:
        _, v = self.predicted(g, t_ord)
        self.var[g] = v
        self.last[g] = max(int(self.last[g]), t_ord)


class IssuerFilter:
    """Kalman filter over [u_I, v_1, ..., v_k] for one issuer."""

    __slots__ = ("hp", "pos", "m", "P", "last", "n_obs")

    def __init__(self, hp: Hyperparams, t_ord: int) -> None:
        self.hp = hp
        self.pos: dict[str, int] = {}
        self.m = np.zeros(1)
        self.P = np.array([[hp.issuer_sd**2]])
        self.last = t_ord
        self.n_obs = 0

    def ensure(self, isin: str) -> int:
        j = self.pos.get(isin)
        if j is None:
            j = self.m.size
            self.pos[isin] = j
            self.m = np.append(self.m, 0.0)
            P = np.zeros((j + 1, j + 1))
            P[:j, :j] = self.P
            P[j, j] = self.hp.bond_sd**2
            self.P = P
        return j

    def _transition(self, dt_days: int) -> tuple[np.ndarray, np.ndarray]:
        dt = max(dt_days, 0) / 365.0
        k = self.m.size
        phi = np.empty(k)
        sd2 = np.empty(k)
        phi[0], sd2[0] = np.exp(-self.hp.kappa_u * dt), self.hp.issuer_sd**2
        phi[1:], sd2[1:] = np.exp(-self.hp.kappa_v * dt), self.hp.bond_sd**2
        return phi, sd2 * (1.0 - phi**2)

    def predicted(self, isin: str | None, t_ord: int) -> tuple[float, float, float, float]:
        """(issuer mean, bond mean, total mean, total var) at t without mutating state.
        Unknown bonds of a known issuer get the stationary bond prior."""
        phi, q = self._transition(t_ord - self.last)
        mu_u = phi[0] * self.m[0]
        var_u = phi[0] ** 2 * self.P[0, 0] + q[0]
        j = self.pos.get(isin) if isin is not None else None
        if j is None:
            return float(mu_u), 0.0, float(mu_u), float(var_u + self.hp.bond_sd**2)
        mu_v = phi[j] * self.m[j]
        var_v = phi[j] ** 2 * self.P[j, j] + q[j]
        cov = phi[0] * phi[j] * self.P[0, j]
        return float(mu_u), float(mu_v), float(mu_u + mu_v), float(var_u + var_v + 2 * cov)

    def advance(self, t_ord: int) -> None:
        if t_ord <= self.last:
            return
        phi, q = self._transition(t_ord - self.last)
        self.m = phi * self.m
        self.P = phi[:, None] * self.P * phi[None, :] + np.diag(q)
        self.last = t_ord


def joint_update(
    factors: FactorBank,
    g: int,
    issuer: IssuerFilter,
    j: int,
    y: float,
    noise_var: float,
    clip: float,
) -> tuple[float, float, bool]:
    """Scalar measurement update of (a_g, u_I, v_j) given residual y.

    Both blocks must already be advanced to the observation time. Returns
    (innovation, innovation variance, clipped?). The innovation is winsorised at
    ``clip * sqrt(S)``, so no single print can move any state mean by more than
    ``clip * gain * sqrt(S)`` (a bounded influence function). The cross-covariance
    created between the factor and issuer blocks is dropped (block-diagonal
    approximation), which keeps the state O(#bonds in issuer) instead of
    O(#bonds in universe). Conformal calibration absorbs the residual mis-scaling.
    """
    Pa = factors.var[g]
    PH = issuer.P[:, 0] + issuer.P[:, j]
    var_I = PH[0] + PH[j]
    S = Pa + var_I + noise_var
    nu = y - factors.mean[g] - (issuer.m[0] + issuer.m[j])
    lim = clip * np.sqrt(S)
    nu_c = float(np.clip(nu, -lim, lim))
    factors.mean[g] += Pa / S * nu_c
    factors.var[g] = Pa - Pa * Pa / S
    issuer.m = issuer.m + PH / S * nu_c
    issuer.P = issuer.P - np.outer(PH, PH) / S
    issuer.n_obs += 1
    return float(nu), float(S), bool(abs(nu) > lim)
