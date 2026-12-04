"""Synthetic Indian corporate-bond market with a known ground truth.

Real OTC trade data is proprietary, and even when you have it you never observe
the *true* fair value, only noisy prints. A simulator gives us both. That lets
us measure point-estimate error against the truth as well as interval coverage
against the next print.

The generator is deliberately richer than the model that later prices it
(misspecification is the realistic case):

* risk-free curve: NSS with mean-reverting level, flight-to-quality in stress;
* systematic credit: rating notch x tenor x sector x seniority x issue size, plus
  rating-group market factors with stochastic volatility and a stress shock;
* idiosyncratic credit: issuer OU process with compound-Poisson jumps
  (IL&FS-style blow-ups in stress) and a bond-level OU basis;
* rating migrations (more downgrades in stress), new issuance, maturities;
* liquidity: heavy-tailed per-bond trade intensity, on-the-run boost, droughts;
* microstructure: Student-t noise scaled by 1/sqrt(notional), plus rare
  fat-finger prints that are several price points off-market.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ivp.bondmath import Bond, clean_price_from_zspread
from ivp.curves.nss import NSSCurve

from .universe import RATINGS, SECTORS, SENIORITIES, SPREAD_SHIFT, rating_group

_BASE_SPREAD_BPS = np.array([55, 80, 105, 135, 180, 230, 290, 370, 450, 560], dtype=float)
_TENOR_SLOPE = np.array([0.07, 0.06, 0.03, -0.03])  # per log(1+tenor), by rating group
_SECTOR_PREMIUM = dict(zip(SECTORS, [-0.15, -0.05, 0.05, 0.08, 0.0, 0.12, 0.15, 0.22]))
_SENIORITY_PREMIUM = {"secured": -0.08, "unsecured": 0.0, "subordinated": 0.25}
_FACTOR_VOL = np.array([0.006, 0.007, 0.009, 0.012])  # daily log-vol by rating group
_STRESS_SHOCK = np.array([0.25, 0.35, 0.50, 0.65])
_GSEC_TENORS = np.array([0.25, 0.5, 1, 2, 3, 4, 5, 7, 10, 14, 20, 30], dtype=float)
_TRUE_TAUS = (2.0, 8.0)


@dataclass(frozen=True)
class SimConfig:
    seed: int = 7
    start: date = date(2023, 1, 2)
    n_days: int = 520
    n_issuers: int = 120
    stress: bool = True
    stress_at: float = 0.62  # fraction of the horizon at which the stress regime begins
    liquidity_median: float = 0.03  # median trades/day per bond
    error_print_rate: float = 0.004


def business_days(start: date, n: int) -> list[date]:
    out, d = [], start
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


@dataclass
class SimulatedMarket:
    bonds: pd.DataFrame
    ratings: pd.DataFrame
    trades: pd.DataFrame
    gsec: pd.DataFrame
    dates: list[date]
    true_log_spread: np.ndarray  # (n_days, n_bonds), shifted-log Z-spread
    true_curve: pd.DataFrame  # per-date NSS betas
    stress_start: date | None
    config: SimConfig

    def write(self, out_dir: str | Path) -> Path:
        out = Path(out_dir)
        (out / "truth").mkdir(parents=True, exist_ok=True)
        csv = {"index": False, "lineterminator": "\n"}  # byte-identical output on every OS
        self.bonds.to_csv(out / "bonds.csv", **csv)
        self.ratings.to_csv(out / "ratings.csv", **csv)
        self.trades.to_csv(out / "trades.csv", **csv)
        self.gsec.to_csv(out / "gsec_curve.csv", **csv)
        self.true_curve.to_csv(out / "truth" / "true_curve.csv", **csv)
        np.savez_compressed(
            out / "truth" / "true_spreads.npz",
            dates=np.array([d.isoformat() for d in self.dates]),
            isins=self.bonds["isin"].to_numpy().astype(str),
            log_spread=self.true_log_spread,
        )
        meta = {k: str(v) for k, v in asdict(self.config).items()}
        meta["stress_start"] = str(self.stress_start)
        pd.Series(meta).to_json(out / "truth" / "meta.json", indent=2)
        return out


def _isin(rng: np.random.Generator, k: int) -> str:
    alnum = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    body = "".join(rng.choice(list(alnum), size=6))
    return f"INE{body}{k:03d}"[:12]


def simulate(cfg: SimConfig = SimConfig()) -> SimulatedMarket:
    rng = np.random.default_rng(cfg.seed)
    dates = business_days(cfg.start, cfg.n_days)
    T = len(dates)
    stress_idx = int(cfg.stress_at * T) if cfg.stress else None

    # ------------------------------------------------------------ issuers
    n_iss = cfg.n_issuers
    iss_sector = rng.choice(len(SECTORS), size=n_iss, p=[0.12, 0.12, 0.12, 0.1, 0.16, 0.18, 0.12, 0.08])
    iss_rating0 = np.clip(np.round(rng.gamma(2.0, 1.3, size=n_iss)).astype(int), 0, len(RATINGS) - 1)
    iss_rating0[np.array([SECTORS[s] == "PSU" for s in iss_sector])] = 0
    iss_size = rng.lognormal(np.log(800), 0.9, size=n_iss)  # outstanding, INR crore

    # ------------------------------------------------------------ bonds
    rows = []
    k = 0
    pre_start = cfg.start - timedelta(days=5 * 365)
    horizon_days = (dates[-1] - cfg.start).days
    for i in range(n_iss):
        for _ in range(int(rng.integers(1, 7))):
            new_issue = rng.random() < 0.18 and horizon_days > 120
            if new_issue:
                issue = cfg.start + timedelta(days=int(rng.integers(30, horizon_days - 60)))
            else:
                issue = pre_start + timedelta(days=int(rng.integers(0, 5 * 365 - 10)))
            tenor = float(rng.choice([1, 2, 3, 3, 5, 5, 5, 7, 7, 10, 10, 15]))
            maturity = issue + timedelta(days=int(round(tenor * 365.25)))
            if maturity <= cfg.start + timedelta(days=45):
                maturity = cfg.start + timedelta(days=int(rng.integers(120, 3 * 365)))
            u = rng.random()
            if u < 0.75:
                freq, dc = 1, "ACT/365F"
            elif u < 0.90:
                freq, dc = 2, "ACT/ACT-ICMA"
            elif u < 0.97:
                freq, dc = 4, "ACT/365F"
            else:
                freq, dc = 12, "30/360"
            senior = SENIORITIES[rng.choice(3, p=[0.55, 0.33, 0.12])]
            if SECTORS[iss_sector[i]] != "Banking" and senior == "subordinated":
                senior = "unsecured"
            zero_coupon = rng.random() < 0.03
            rows.append(
                dict(
                    isin=_isin(rng, k),
                    issuer_id=f"ISS{i:03d}",
                    sector=SECTORS[iss_sector[i]],
                    seniority=senior,
                    issue_date=issue,
                    maturity_date=maturity,
                    coupon=0.0 if zero_coupon else np.nan,  # set below from issue-time yield
                    frequency=freq,
                    day_count=dc,
                    issue_size_cr=float(np.round(rng.lognormal(np.log(300), 0.8), 0) + 25),
                    _issuer=i,
                )
            )
            k += 1
    bonds = pd.DataFrame(rows)
    nb = len(bonds)
    b_iss = bonds["_issuer"].to_numpy()

    # ------------------------------------------------------------ risk-free curve
    level = np.empty(T)
    level[0] = 0.0715
    for t in range(1, T):
        level[t] = level[t - 1] + 0.02 * (0.070 - level[t - 1]) + 0.00035 * rng.standard_normal()
    slope = -0.009 + np.cumsum(0.00012 * rng.standard_normal(T))
    curv = 0.006 + np.cumsum(0.00010 * rng.standard_normal(T))
    b3 = np.full(T, 0.002)
    if stress_idx is not None:
        ramp = np.clip((np.arange(T) - stress_idx) / 10.0, 0, 1)
        level -= 0.0030 * ramp  # flight to quality
        slope -= 0.0040 * ramp  # steepening as short end is cut
    true_curve = pd.DataFrame(
        {"date": dates, "b0": level, "b1": slope, "b2": curv, "b3": b3,
         "tau1": _TRUE_TAUS[0], "tau2": _TRUE_TAUS[1]}
    )
    curves = [
        NSSCurve((level[t], slope[t], curv[t], b3[t]), *_TRUE_TAUS) for t in range(T)
    ]
    gsec_rows = []
    for t, d in enumerate(dates):
        z = curves[t](_GSEC_TENORS) + 0.0002 * rng.standard_normal(_GSEC_TENORS.size)
        gsec_rows += [(d, float(tn), float(r)) for tn, r in zip(_GSEC_TENORS, z)]
    gsec = pd.DataFrame(gsec_rows, columns=["date", "tenor", "zero_rate"])

    # ------------------------------------------------------------ ratings path
    rating = np.empty((T, n_iss), dtype=int)
    rating[0] = iss_rating0
    rating_rows = [(cfg.start - timedelta(days=1), f"ISS{i:03d}", RATINGS[iss_rating0[i]]) for i in range(n_iss)]
    in_stress = np.zeros(T, dtype=bool)
    if stress_idx is not None:
        in_stress[stress_idx : stress_idx + 60] = True

    # idiosyncratic issuer state with jumps
    hl_u, sd_u = 90 / 365, 0.12
    ku = np.log(2) / hl_u
    dt = 1 / 252
    phi_u = np.exp(-ku * dt)
    q_u = sd_u * np.sqrt(1 - phi_u**2)
    u = np.zeros((T, n_iss))
    u[0] = sd_u * rng.standard_normal(n_iss)

    blowups: set[int] = set()
    if stress_idx is not None:
        fragile = [i for i in range(n_iss) if SECTORS[iss_sector[i]] in ("NBFC", "Housing Finance")]
        if fragile:
            blowups = set(rng.choice(fragile, size=min(2, len(fragile)), replace=False).tolist())

    for t in range(1, T):
        jumps = rng.random(n_iss) < (0.5 * dt * (4.0 if in_stress[t] else 1.0))
        u[t] = phi_u * u[t - 1] + q_u * rng.standard_normal(n_iss)
        u[t] += jumps * rng.normal(0.15, 0.10, size=n_iss)
        rating[t] = rating[t - 1]
        p_move = 0.0004 * (5.0 if in_stress[t] else 1.0)
        movers = np.where(rng.random(n_iss) < p_move)[0]
        for i in movers:
            down = rng.random() < (0.85 if in_stress[t] else 0.6)
            new = int(np.clip(rating[t, i] + (1 if down else -1), 0, len(RATINGS) - 1))
            if new != rating[t, i]:
                rating[t, i] = new
                rating_rows.append((dates[t], f"ISS{i:03d}", RATINGS[new]))
        if stress_idx is not None and t == stress_idx + 3:
            for i in blowups:
                u[t, i] += 1.1  # credit event: spread roughly triples
                new = int(min(rating[t, i] + 4, len(RATINGS) - 1))
                rating[t, i] = new
                rating_rows.append((dates[t + 2] if t + 2 < T else dates[t], f"ISS{i:03d}", RATINGS[new]))
    # Published rating actions. For blow-ups the agency acts 2 days after the market
    # reprices (the spread jump is in `u`), mirroring how IL&FS-type events unfolded.
    ratings = pd.DataFrame(rating_rows, columns=["date", "issuer_id", "rating"])

    # ------------------------------------------------------------ market factors
    f = np.zeros((T, 4))
    vol_mult = np.ones(T)
    for t in range(1, T):
        vol_mult[t] = 1.0 + 0.94 * (vol_mult[t - 1] - 1.0) + 0.05 * abs(rng.standard_normal())
        if in_stress[t]:
            vol_mult[t] = max(vol_mult[t], 2.5)
        f[t] = f[t - 1] + _FACTOR_VOL * vol_mult[t] * rng.standard_normal(4)
    if stress_idx is not None:
        tt = np.arange(T) - stress_idx
        shock = np.clip(tt / 10.0, 0, 1) - 0.5 * np.clip(1 - np.exp(-np.maximum(tt - 10, 0) / 60.0), 0, 1)
        f += np.outer(shock, _STRESS_SHOCK)

    # ------------------------------------------------------------ bond-level basis
    hl_v, sd_v = 40 / 365, 0.05
    phi_v = np.exp(-np.log(2) / hl_v * dt)
    v = np.zeros((T, nb))
    v[0] = sd_v * rng.standard_normal(nb)
    for t in range(1, T):
        v[t] = phi_v * v[t - 1] + sd_v * np.sqrt(1 - phi_v**2) * rng.standard_normal(nb)

    # ------------------------------------------------------------ true spreads
    sect = np.array([_SECTOR_PREMIUM[s] for s in bonds["sector"]])
    seni = np.array([_SENIORITY_PREMIUM[s] for s in bonds["seniority"]])
    size = -0.05 * np.log(bonds["issue_size_cr"].to_numpy() / 300.0)
    mat_ord = np.array([d.toordinal() for d in bonds["maturity_date"]])
    date_ord = np.array([d.toordinal() for d in dates])
    tau = np.maximum((mat_ord[None, :] - date_ord[:, None]) / 365.0, 0.0)  # (T, nb)
    r_b = rating[:, b_iss]  # (T, nb)
    grp = np.vectorize(lambda r: rating_group(RATINGS[r]))(r_b)
    base = np.log(_BASE_SPREAD_BPS[r_b] / 1e4 + SPREAD_SHIFT)
    x = (
        base
        + _TENOR_SLOPE[grp] * np.log1p(tau)
        + sect + seni + size
        + np.take_along_axis(f, grp, axis=1)
        + u[:, b_iss]
        + v
    )

    # coupons: set at issue-time fair yield, rounded to 1bp (zero-coupon kept at 0)
    issue_ord = np.array([d.toordinal() for d in bonds["issue_date"]])
    coupons = bonds["coupon"].to_numpy(dtype=float)
    for j in range(nb):
        if coupons[j] == 0.0:
            continue
        t_idx = int(np.clip(np.searchsorted(date_ord, issue_ord[j]), 0, T - 1))
        ten = (mat_ord[j] - issue_ord[j]) / 365.0
        rf = float(curves[t_idx](ten))
        s = float(np.exp(x[t_idx, j]) - SPREAD_SHIFT)
        coupons[j] = round(rf + s + 0.0005 * rng.standard_normal(), 4)
    bonds["coupon"] = coupons

    bond_objs = [
        Bond(r.isin, r.issue_date, r.maturity_date, float(r.coupon), int(r.frequency), r.day_count)
        for r in bonds.itertuples()
    ]

    # ------------------------------------------------------------ trades
    lam = rng.lognormal(np.log(cfg.liquidity_median), 1.3, size=nb)
    lam *= (iss_size[b_iss] / 800.0) ** 0.3
    lam = np.minimum(lam, 3.0)
    isins = bonds["isin"].to_numpy()
    trade_rows = []
    tid = 0
    for t, d in enumerate(dates):
        alive = (issue_ord <= date_ord[t]) & (mat_ord > date_ord[t] + 7)
        on_the_run = 1.0 + 3.0 * np.exp(-np.maximum(date_ord[t] - issue_ord, 0) / 90.0)
        drought = 0.45 if in_stress[t] else 1.0
        counts = rng.poisson(lam * on_the_run * drought) * alive
        for j in np.nonzero(counts)[0]:
            for _ in range(int(counts[j])):
                notional = round(float(rng.lognormal(np.log(5.0), 1.0)) + 0.01, 2)
                scale = 0.02 + 0.06 / np.sqrt(notional)
                noise = scale * rng.standard_t(4) / np.sqrt(2.0)
                z = float(np.exp(x[t, j] + noise) - SPREAD_SHIFT)
                price = float(clean_price_from_zspread(bond_objs[j], d, curves[t], z))
                if rng.random() < cfg.error_print_rate:
                    price += float(rng.choice([-1, 1]) * rng.uniform(1.0, 5.0))
                trade_rows.append((f"T{tid:07d}", d, isins[j], round(price, 4), notional))
                tid += 1
    trades = pd.DataFrame(trade_rows, columns=["trade_id", "date", "isin", "clean_price", "notional_cr"])

    bonds = bonds.drop(columns="_issuer")
    return SimulatedMarket(
        bonds=bonds,
        ratings=ratings,
        trades=trades,
        gsec=gsec,
        dates=dates,
        true_log_spread=x,
        true_curve=true_curve,
        stress_start=dates[stress_idx] if stress_idx is not None else None,
        config=cfg,
    )
