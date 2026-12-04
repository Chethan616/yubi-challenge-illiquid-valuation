"""ValuationEngine: event-sourced pricing of illiquid bonds with calibrated intervals.

Lifecycle
---------
1. ``fit(train_end)``: estimate the static spread surface and the state-space
   hyperparameters using trades dated <= ``train_end`` only, then replay those
   trades to warm up the latent states.
2. ``ingest(trades)``: append new prints. Each print is processed as
   *predict -> score -> update*. The pre-trade prediction is scored against the
   print (this feeds the online conformal calibrator), and only then is the
   print absorbed into the state. Duplicates (same trade_id) are ignored.
   Out-of-order arrivals trigger a deterministic replay, so the final state
   depends only on the *set* of events, never on their arrival order.
3. ``quote(isin, as_of)``: read-only valuation of any bond (traded, stale,
   never traded, or a new term sheet) with point estimate, model-based
   fair-value interval and conformal trade-price interval.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np
import pandas as pd
from scipy.special import ndtri

from ivp.bondmath import Bond, clean_price_from_zspread, yield_from_clean_price, zspread_from_clean_price
from ivp.data.loader import MarketData
from ivp.data.universe import RATINGS, RATING_GROUPS, SECTORS, SENIORITIES, SPREAD_SHIFT

from . import hyperparams as hpest
from .conformal import MondrianACI
from .statespace import FactorBank, Hyperparams, IssuerFilter, joint_update
from .systematic import SpreadSurface, group_of_notch

STALENESS_EDGES = (7, 30, 120)
STALENESS_LABELS = ("<=7d", "8-30d", "31-120d", ">120d/never")


def staleness_bucket(days: float | None) -> int:
    if days is None or not math.isfinite(days):
        return len(STALENESS_EDGES)
    for k, edge in enumerate(STALENESS_EDGES):
        if days <= edge:
            return k
    return len(STALENESS_EDGES)


@dataclass(frozen=True)
class EngineConfig:
    levels: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)
    aci_gamma: float = 0.005
    aci_window: int = 1000
    ref_notional_cr: float = 5.0  # trade size the quoted trade-price interval refers to
    # Volatility-scaled conformal score: s = |x - mu| / (sigma * sqrt(lambda_t)), where lambda_t is an
    # EWMA of past squared standardised errors. lambda_t is known *before* the print arrives, so the
    # score stays predictable and the ACI guarantee is untouched; it just lets the interval react within
    # days to a volatility regime change instead of waiting for alpha_t to drift.
    vol_scaled_scores: bool = True
    inflation_halflife: float = 100.0  # scored prints
    grade_edges_bps: tuple[float, float, float] = (30.0, 75.0, 150.0)


@dataclass(frozen=True)
class BondMeta:
    bond: Bond
    issuer_id: str
    sector: int
    seniority: int
    size_cr: float


@dataclass
class Quote:
    isin: str
    as_of: date
    rating: str
    clean_price: float
    ytm_xirr: float
    z_spread_bps: float
    fair_ci: dict[float, tuple[float, float]]  # level -> (low, high) clean price
    trade_pi: dict[float, tuple[float | None, float | None]]
    sigma_fair: float  # std-dev in shifted-log spread space
    staleness_days: float | None
    staleness_bucket: str
    last_trade_price: float | None
    bond_trade_count: int
    issuer_trade_count: int
    cold_start: bool
    grade: str
    components_bps: dict[str, float]
    x: float = field(repr=False, default=0.0)

    def to_dict(self) -> dict:
        d = {
            "isin": self.isin, "as_of": self.as_of.isoformat(), "rating": self.rating,
            "clean_price": round(self.clean_price, 4), "ytm_xirr_pct": round(100 * self.ytm_xirr, 4),
            "z_spread_bps": round(self.z_spread_bps, 2), "grade": self.grade,
            "staleness_days": self.staleness_days, "staleness_bucket": self.staleness_bucket,
            "last_trade_price": self.last_trade_price, "bond_trade_count": self.bond_trade_count,
            "issuer_trade_count": self.issuer_trade_count, "cold_start": self.cold_start,
            "components_bps": {k: round(v, 2) for k, v in self.components_bps.items()},
        }
        for lvl, (lo, hi) in self.fair_ci.items():
            d[f"fair_ci_{int(lvl * 100)}"] = [round(lo, 4), round(hi, 4)]
        for lvl, (lo, hi) in self.trade_pi.items():
            d[f"trade_pi_{int(lvl * 100)}"] = [None if lo is None else round(lo, 4),
                                               None if hi is None else round(hi, 4)]
        return d


class ValuationEngine:
    def __init__(self, data: MarketData, config: EngineConfig = EngineConfig()) -> None:
        self.data = data
        self.cfg = config
        self.levels = np.asarray(config.levels)
        self._z_levels = ndtri(0.5 + self.levels / 2)  # two-sided Gaussian multipliers
        self.meta: dict[str, BondMeta] = {}
        sec_idx = {s: i for i, s in enumerate(SECTORS)}
        sen_idx = {s: i for i, s in enumerate(SENIORITIES)}
        for r in data.bonds.itertuples():
            self.meta[r.isin] = BondMeta(data.bond_objs[r.isin], r.issuer_id, sec_idx[r.sector],
                                         sen_idx[r.seniority], float(r.issue_size_cr))
        self.obs = self._observe(self.data.trades)
        self._rows = list(self.obs.itertuples(index=False))
        self._keys = [(int(r.t_ord), str(r.trade_id)) for r in self._rows]
        self._pos = {k[1]: i for i, k in enumerate(self._keys)}
        self.surface: SpreadSurface | None = None
        self.hp: Hyperparams | None = None
        self.fit_diagnostics: dict = {}
        self.train_end: date | None = None
        self._reset_state()

    # ================================================================== observations
    def _observe(self, t: pd.DataFrame) -> pd.DataFrame:
        """Convert prints to the model's coordinate x = log(Z + S0). Uses only the
        risk-free curve published on the trade date, so it carries no look-ahead."""
        xs, notches, reasons = [], [], []
        for row in t.itertuples():
            m = self.meta[row.isin]
            notch = self.data.rating_notch(m.issuer_id, row.date)
            if notch is None:
                xs.append(np.nan); notches.append(-1); reasons.append("unrated"); continue
            try:
                z = zspread_from_clean_price(m.bond, row.date, self.data.curve(row.date), row.clean_price)
            except (ValueError, KeyError):
                xs.append(np.nan); notches.append(notch); reasons.append("no_spread_solution"); continue
            if z + SPREAD_SHIFT <= 1e-5:
                xs.append(np.nan); notches.append(notch); reasons.append("spread_below_floor"); continue
            xs.append(math.log(z + SPREAD_SHIFT)); notches.append(notch); reasons.append("")
        out = t.copy()
        out["x"] = xs
        out["notch"] = notches
        out["reject"] = reasons
        out["t_ord"] = [d.toordinal() for d in out["date"]]
        return out

    # ================================================================== fitting
    def fit(self, train_end: date) -> "ValuationEngine":
        tr = self.obs[(self.obs["date"] <= train_end) & (self.obs["reject"] == "")]
        if tr.empty:
            raise ValueError("no usable training trades before train_end")
        start = tr["t_ord"].min()
        week = ((tr["t_ord"] - start) // 7).to_numpy()
        isins = tr["isin"].to_numpy()
        meta = [self.meta[i] for i in isins]
        tau = np.array([(m.bond.maturity_date.toordinal() - t) / 365.0 for m, t in zip(meta, tr["t_ord"])])
        sector = np.array([m.sector for m in meta])
        senior = np.array([m.seniority for m in meta])
        size = np.array([m.size_cr for m in meta])
        notch = tr["notch"].to_numpy()
        x = tr["x"].to_numpy()
        surface, resid, fe = SpreadSurface.fit(x, notch, tau, sector, senior, size, week)

        g = group_of_notch(notch)
        fe_counts = np.zeros_like(fe)
        np.add.at(fe_counts, (week, g), 1.0)
        bond_code = pd.factorize(isins)[0]
        issuer_code = pd.factorize(np.array([m.issuer_id for m in meta]))[0]
        hp, diag = hpest.estimate(resid, tr["t_ord"].to_numpy(), bond_code, issuer_code,
                                  tr["notional_cr"].to_numpy(), fe, fe_counts)
        self.surface, self.hp, self.train_end = surface, hp, train_end
        self._start_ord = int(start)
        self.fit_diagnostics = {**diag, "train_trades": int(len(tr)), "hyperparams": hp.to_dict(),
                                "surface_resid_scale": surface.resid_scale}
        self._reset_state()
        self.ingest(self.obs[self.obs["date"] <= train_end])
        return self

    # ================================================================== state
    def _reset_state(self) -> None:
        self.factors: FactorBank | None = FactorBank(self.hp, getattr(self, "_start_ord", 0)) if self.hp else None
        self.issuers: dict[str, IssuerFilter] = {}
        self.last_trade: dict[str, tuple[int, float]] = {}
        self.bond_count: dict[str, int] = {}
        self.aci = MondrianACI(self.levels, len(STALENESS_LABELS), self.cfg.aci_gamma, self.cfg.aci_window)
        self.inflation = 1.0
        self.scored: list[dict] = []
        self.seen: set[str] = set()
        self.horizon: tuple[int, str] = (-1, "")
        self._log: list[int] = []  # positions into self._rows, kept in (date, trade_id) order

    def _require_fit(self) -> None:
        if self.surface is None or self.hp is None:
            raise RuntimeError("engine is not fitted; call fit(train_end) first")

    def _static(self, meta: BondMeta, notch: int, t_ord: int) -> dict[str, float]:
        tau = (meta.bond.maturity_date.toordinal() - t_ord) / 365.0
        comps = self.surface.components(notch, tau, meta.sector, meta.seniority, meta.size_cr)
        return {k: float(v) for k, v in comps.items()}

    # ================================================================== ingestion
    def ingest(self, trades: pd.DataFrame) -> int:
        """Ingest prints (identified by trade_id; unknown ids are ignored).
        Returns the number of new events applied. Idempotent: re-sending a trade_id is a no-op."""
        self._require_fit()
        new = []
        for tid in dict.fromkeys(trades["trade_id"].astype(str)):
            p = self._pos.get(tid)
            if p is not None and tid not in self.seen:
                new.append(p)
        if not new:
            return 0
        new.sort(key=self._keys.__getitem__)
        late = self._keys[new[0]] < self.horizon
        self._log.extend(new)
        if late:  # out-of-order arrival: deterministic replay of the full event log
            log = sorted(self._log, key=self._keys.__getitem__)
            self._reset_state()
            self._log = log
            todo = log
        else:
            todo = new
        for p in todo:
            self._process(self._rows[p])
        return len(new)

    def submit(self, trades: pd.DataFrame) -> dict:
        """Accept *new* raw prints (trade_id, date, isin, clean_price, notional_cr): validate,
        convert, append to the event store and ingest. Returns counts by outcome."""
        df = trades.copy()
        df["trade_id"] = df["trade_id"].astype(str)
        df["date"] = pd.to_datetime(df["date"]).dt.date
        bad = ~df["isin"].isin(self.meta) | ~(df["clean_price"] > 0) | ~(df["notional_cr"] > 0)
        bad |= np.array([not (i in self.meta and self.meta[i].bond.is_alive(d))
                         for i, d in zip(df["isin"], df["date"])], dtype=bool)
        dup = df["trade_id"].isin(self._pos)
        fresh = df[~bad & ~dup].drop_duplicates("trade_id")
        if not fresh.empty:
            o = self._observe(fresh.reset_index(drop=True))
            self.obs = pd.concat([self.obs, o], ignore_index=True)
            for r in o.itertuples(index=False):
                self._pos[str(r.trade_id)] = len(self._rows)
                self._rows.append(r)
                self._keys.append((int(r.t_ord), str(r.trade_id)))
        applied = self.ingest(fresh) if not fresh.empty else 0
        return {"applied": applied, "rejected": int(bad.sum()), "duplicates": int((dup & ~bad).sum())}

    def _process(self, row) -> None:
        self.seen.add(row.trade_id)
        self.horizon = max(self.horizon, (int(row.t_ord), str(row.trade_id)))
        if row.reject:
            return
        meta = self.meta[row.isin]
        t = int(row.t_ord)
        notch = int(row.notch)
        g = int(group_of_notch(notch))
        self.factors.advance(g, t)
        filt = self.issuers.get(meta.issuer_id)
        if filt is None:
            filt = self.issuers[meta.issuer_id] = IssuerFilter(self.hp, t)
        filt.advance(t)
        j = filt.ensure(row.isin)
        m = sum(self._static(meta, notch, t).values())

        if row.date > self.train_end:
            mu = m + self.factors.mean[g] + filt.m[0] + filt.m[j]
            var_fair = self.factors.var[g] + filt.P[0, 0] + filt.P[j, j] + 2 * filt.P[0, j]
            noise = self.hp.noise_var(row.notional_cr)
            sigma = math.sqrt(var_fair + noise)
            sigma_cp = sigma * math.sqrt(self.inflation) if self.cfg.vol_scaled_scores else sigma
            last = self.last_trade.get(row.isin)
            stale = None if last is None else t - last[0]
            cat = staleness_bucket(stale)
            q_raw, q_nest = self.aci.multipliers(cat)
            z = abs(row.x - mu) / sigma
            err = self.aci.update(cat, abs(row.x - mu) / sigma_cp, q_raw)
            w = math.log(2) / self.cfg.inflation_halflife
            self.inflation = float(np.clip((1 - w) * self.inflation + w * z**2, 0.25, 25.0))
            self.scored.append({
                "trade_id": row.trade_id, "date": row.date, "isin": row.isin, "x": row.x, "mu": mu,
                "sigma": sigma_cp, "sigma_raw": sigma, "sigma_fair": math.sqrt(var_fair), "score": z, "category": cat,
                "staleness": stale, "group": g, "notional_cr": row.notional_cr,
                "clean_price": row.clean_price, **{f"q{int(l * 100)}": q for l, q in zip(self.levels, q_nest)},
                **{f"miss{int(l * 100)}": e for l, e in zip(self.levels, err)},
            })

        joint_update(self.factors, g, filt, j, row.x - m, self.hp.noise_var(row.notional_cr), self.hp.clip)
        self.last_trade[row.isin] = (t, float(row.clean_price))
        self.bond_count[row.isin] = self.bond_count.get(row.isin, 0) + 1

    # ================================================================== quoting
    def register_bond(self, bond: Bond, issuer_id: str, sector: str, seniority: str, size_cr: float) -> BondMeta:
        """Make a not-yet-traded term sheet (e.g. a private placement) quotable."""
        meta = BondMeta(bond, issuer_id, SECTORS.index(sector), SENIORITIES.index(seniority), float(size_cr))
        self.meta[bond.isin] = meta
        return meta

    def quote(self, isin: str, as_of: date) -> Quote:
        self._require_fit()
        if isin not in self.meta:
            raise KeyError(f"unknown isin {isin}")
        meta = self.meta[isin]
        if not meta.bond.is_alive(as_of):
            raise ValueError(f"{isin} is not alive on {as_of}")
        t = as_of.toordinal()
        if t < self.horizon[0]:
            raise ValueError(f"as_of {as_of} precedes engine horizon; use quote_as_of() to replay")
        notch = self.data.rating_notch(meta.issuer_id, as_of)
        if notch is None:
            raise ValueError(f"issuer {meta.issuer_id} has no published rating on {as_of}")
        g = int(group_of_notch(notch))
        comps = self._static(meta, notch, t)
        fa, pa = self.factors.predicted(g, t)
        filt = self.issuers.get(meta.issuer_id)
        if filt is None:
            mu_u, mu_v, var_i = 0.0, 0.0, self.hp.issuer_sd**2 + self.hp.bond_sd**2
            issuer_n = 0
        else:
            mu_u, mu_v, _, var_i = filt.predicted(isin, t)
            issuer_n = filt.n_obs
        x = sum(comps.values()) + fa + mu_u + mu_v
        var_fair = pa + var_i
        last = self.last_trade.get(isin)
        stale = None if last is None else float(t - last[0])
        cat = staleness_bucket(stale)
        _, q_nest = self.aci.multipliers(cat)
        sd_trade = math.sqrt(var_fair + self.hp.noise_var(self.cfg.ref_notional_cr))
        if self.cfg.vol_scaled_scores:
            sd_trade *= math.sqrt(self.inflation)
        sd_fair = math.sqrt(var_fair * self.inflation)

        pts = [x]
        for zf in self._z_levels:
            pts += [x - zf * sd_fair, x + zf * sd_fair]
        for q in q_nest:
            pts += [x - q * sd_trade if np.isfinite(q) else np.nan, x + q * sd_trade if np.isfinite(q) else np.nan]
        pts = np.asarray(pts)
        finite = np.isfinite(pts)
        spreads = np.where(finite, np.exp(np.where(finite, pts, 0.0)) - SPREAD_SHIFT, np.nan)
        curve = self.data.curve(as_of)
        prices = np.full(pts.size, np.nan)
        prices[finite] = clean_price_from_zspread(meta.bond, as_of, curve, spreads[finite])
        price = float(prices[0])
        nl = len(self.levels)
        # price is decreasing in spread: the high-spread bound is the low-price bound
        fair_ci = {float(l): (float(prices[2 + 2 * i]), float(prices[1 + 2 * i])) for i, l in enumerate(self.levels)}
        off = 1 + 2 * nl
        trade_pi = {}
        for i, l in enumerate(self.levels):
            lo, hi = prices[off + 2 * i + 1], prices[off + 2 * i]
            trade_pi[float(l)] = (None if np.isnan(lo) else float(lo), None if np.isnan(hi) else float(hi))

        # spread waterfall in bps: cumulative levels in shifted-log space -> bps deltas
        layers = [("systematic", sum(comps.values())), ("market_factor", fa), ("issuer", mu_u), ("bond_basis", mu_v)]
        comp_bps, acc, prev = {}, 0.0, None
        for name, val in layers:
            acc += val
            s_bps = (math.exp(acc) - SPREAD_SHIFT) * 1e4
            comp_bps[name] = s_bps if prev is None else s_bps - prev
            prev = s_bps
        i90 = list(self.levels).index(0.9) if 0.9 in self.levels else nl - 1
        width_bps = (spreads[2 + 2 * i90] - spreads[1 + 2 * i90]) * 1e4
        e = self.cfg.grade_edges_bps
        grade = "A" if width_bps <= e[0] else "B" if width_bps <= e[1] else "C" if width_bps <= e[2] else "D"
        try:
            ytm = yield_from_clean_price(meta.bond, as_of, price, "xirr")
        except ValueError:
            ytm = float("nan")
        return Quote(
            isin=isin, as_of=as_of, rating=RATINGS[notch], clean_price=price, ytm_xirr=ytm,
            z_spread_bps=float(spreads[0] * 1e4), fair_ci=fair_ci, trade_pi=trade_pi,
            sigma_fair=sd_fair, staleness_days=stale, staleness_bucket=STALENESS_LABELS[cat],
            last_trade_price=None if last is None else last[1],
            bond_trade_count=self.bond_count.get(isin, 0), issuer_trade_count=issuer_n,
            cold_start=filt is None, grade=grade, components_bps=comp_bps, x=float(x),
        )

    def quote_universe(self, as_of: date) -> pd.DataFrame:
        rows = []
        for isin, meta in self.meta.items():
            if not meta.bond.is_alive(as_of):
                continue
            try:
                q = self.quote(isin, as_of)
            except ValueError:
                continue
            d = q.to_dict()
            d["x"] = q.x
            d["sigma_fair"] = q.sigma_fair
            rows.append(d)
        return pd.DataFrame(rows)

    def replay_until(self, as_of: date) -> "ValuationEngine":
        """A copy of this fitted engine that has seen only events dated <= as_of."""
        twin = ValuationEngine.__new__(ValuationEngine)
        twin.__dict__.update(self.__dict__)  # fitted parameters and the event store
        twin.meta = dict(self.meta)
        twin._rows, twin._keys, twin._pos = list(self._rows), list(self._keys), dict(self._pos)
        twin._reset_state()
        keep = [self._rows[p].trade_id for p in self._log if self._rows[p].date <= as_of]
        twin.ingest(pd.DataFrame({"trade_id": keep}))
        return twin

    @property
    def group_names(self) -> tuple[str, ...]:
        return RATING_GROUPS
