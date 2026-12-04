"""Walk-forward backtest: strictly causal, day by day.

For every trading day after the training window:
  1. each print is predicted *before* it is seen (engine and baselines alike);
  2. the engine ingests the day's prints;
  3. on snapshot days the whole universe is valued and, when ground truth is
     available (simulated data), compared with the true fair value.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from ivp.bondmath import clean_price_from_zspread
from ivp.curves.nss import NSSCurve
from ivp.data.loader import MarketData, load_dir
from ivp.data.universe import SPREAD_SHIFT
from ivp.model.engine import STALENESS_LABELS, EngineConfig, ValuationEngine
from ivp.model.conformal import aci_bound

from . import metrics as M
from .baselines import LastSpread, MatrixPricer


@dataclass
class Truth:
    dates: list[date]
    isins: list[str]
    log_spread: np.ndarray
    curves: dict[date, NSSCurve]
    stress_start: date | None

    @classmethod
    def load(cls, data_dir: Path) -> "Truth | None":
        f = data_dir / "truth" / "true_spreads.npz"
        if not f.exists():
            return None
        z = np.load(f, allow_pickle=False)
        dates = [date.fromisoformat(s) for s in z["dates"]]
        tc = pd.read_csv(data_dir / "truth" / "true_curve.csv")
        curves = {date.fromisoformat(r.date): NSSCurve((r.b0, r.b1, r.b2, r.b3), r.tau1, r.tau2)
                  for r in tc.itertuples()}
        meta = json.loads((data_dir / "truth" / "meta.json").read_text())
        ss = meta.get("stress_start")
        return cls(dates, list(z["isins"]), z["log_spread"], curves,
                   date.fromisoformat(ss) if ss and ss != "None" else None)

    def x(self, d: date, isin: str) -> float:
        return float(self.log_spread[self._di[d], self._bi[isin]])

    def __post_init__(self) -> None:
        self._di = {d: i for i, d in enumerate(self.dates)}
        self._bi = {b: i for i, b in enumerate(self.isins)}


def _bps(x: np.ndarray | float) -> np.ndarray | float:
    return (np.exp(x) - SPREAD_SHIFT) * 1e4


def run_backtest(
    data_dir: str | Path,
    train_frac: float = 0.35,
    snapshot_every: int = 10,
    config: EngineConfig = EngineConfig(),
    verbose: bool = True,
) -> dict:
    data_dir = Path(data_dir)
    t0 = time.perf_counter()
    data: MarketData = load_dir(data_dir)
    truth = Truth.load(data_dir)
    t_load = time.perf_counter() - t0

    dates = data.trading_dates
    train_end = dates[int(train_frac * len(dates))]
    eng = ValuationEngine(data, config)
    t1 = time.perf_counter()
    eng.fit(train_end)
    t_fit = time.perf_counter() - t1
    obs = eng.obs
    if verbose:
        print(f"[fit] train_end={train_end} trades={eng.fit_diagnostics['train_trades']} ({t_fit:.2f}s)")

    # ---------------------------------------------------------- baselines warm-up
    matrix, last = MatrixPricer(), LastSpread()
    good = obs[obs["reject"] == ""]
    tau_of = {i: m.bond.maturity_date.toordinal() for i, m in eng.meta.items()}
    for r in good[good["date"] <= train_end].itertuples():
        tau = (tau_of[r.isin] - r.t_ord) / 365
        matrix.add(r.t_ord, r.notch, tau, r.x)
        last.add(r.isin, r.x)

    # pick showcase bonds for fan charts: liquid, sparse, never-traded-in-train, stressed issuer
    showcase = _pick_showcase(eng, good, train_end, truth)
    fan_rows: list[dict] = []
    base_rows: list[dict] = []
    snap_rows: list[pd.DataFrame] = []
    t_ingest = 0.0
    n_ingested = 0
    test_days = [d for d in dates if d > train_end]
    by_day = {d: g for d, g in good.groupby("date")}
    all_by_day = {d: g for d, g in obs.groupby("date")}

    for k, d in enumerate(test_days):
        day = by_day.get(d)
        if day is not None:
            for r in day.itertuples():  # causal baseline predictions, then baseline update
                tau = (tau_of[r.isin] - r.t_ord) / 365
                mx = matrix.predict(r.t_ord, r.notch, tau)
                lx = last.predict(r.isin)
                base_rows.append({"trade_id": r.trade_id, "matrix_x": mx,
                                  "last_x": lx if np.isfinite(lx) else mx})
                matrix.add(r.t_ord, r.notch, tau, r.x)
                last.add(r.isin, r.x)
        raw = all_by_day.get(d)
        if raw is not None:
            ts = time.perf_counter()
            n_ingested += eng.ingest(raw)
            t_ingest += time.perf_counter() - ts

        for isin in showcase.values():
            if eng.meta[isin].bond.is_alive(d):
                try:
                    q = eng.quote(isin, d)
                except ValueError:
                    continue
                fan_rows.append({"date": d, "isin": isin, "price": q.clean_price,
                                 "fair_lo": q.fair_ci[0.9][0], "fair_hi": q.fair_ci[0.9][1],
                                 "pi_lo": q.trade_pi[0.9][0], "pi_hi": q.trade_pi[0.9][1],
                                 "true_price": _true_price(eng, truth, isin, d)})

        if k % snapshot_every == 0 or k == len(test_days) - 1:
            snap = eng.quote_universe(d)
            if snap.empty:
                continue
            snap["date"] = d
            snap["matrix_x"] = [matrix.predict(d.toordinal(), eng.data.rating_notch(eng.meta[i].issuer_id, d) or 0,
                                               (tau_of[i] - d.toordinal()) / 365) for i in snap["isin"]]
            lx = [last.predict(i) for i in snap["isin"]]
            snap["last_x"] = np.where(np.isfinite(lx), lx, snap["matrix_x"])
            if truth is not None:
                snap["true_x"] = [truth.x(d, i) for i in snap["isin"]]
                snap["true_price"] = [_true_price(eng, truth, i, d) for i in snap["isin"]]
                curve = eng.data.curve(d)
                for col in ("matrix", "last"):
                    snap[f"{col}_price"] = [
                        float(clean_price_from_zspread(eng.meta[i].bond, d, curve, float(_bps(x) / 1e4)))
                        if np.isfinite(x) else np.nan for i, x in zip(snap["isin"], snap[f"{col}_x"])]
            snap_rows.append(snap)

    scored = pd.DataFrame(eng.scored).merge(pd.DataFrame(base_rows), on="trade_id", how="left")
    snaps = pd.concat(snap_rows, ignore_index=True) if snap_rows else pd.DataFrame()
    final_day = test_days[-1]
    valuations = eng.quote_universe(final_day)

    lat = _latency(eng, final_day)
    perf = {
        "load_s": t_load, "fit_s": t_fit, "ingest_s": t_ingest,
        "ingest_trades_per_s": n_ingested / max(t_ingest, 1e-9), **lat,
    }
    summary = summarise(scored, snaps, eng, truth, train_end, config)
    summary["performance"] = perf
    summary["data"] = {
        "bonds": int(len(data.bonds)), "issuers": int(data.bonds["issuer_id"].nunique()),
        "trades": int(len(data.trades)), "quarantined": int(len(data.quarantine)),
        "rejected_prints": obs["reject"].replace("", np.nan).dropna().value_counts().to_dict(),
        "first_date": str(dates[0]), "last_date": str(dates[-1]), "train_end": str(train_end),
        "test_days": len(test_days), "bonds_never_traded": int(len(data.bonds) - good["isin"].nunique()),
    }
    summary["fit"] = eng.fit_diagnostics
    summary["showcase"] = showcase
    return {"summary": summary, "scored": scored, "snapshots": snaps, "valuations": valuations,
            "fan": pd.DataFrame(fan_rows), "engine": eng, "truth": truth}


def _true_price(eng: ValuationEngine, truth: Truth | None, isin: str, d: date) -> float:
    if truth is None:
        return float("nan")
    s = float(_bps(truth.x(d, isin)) / 1e4)
    return float(clean_price_from_zspread(eng.meta[isin].bond, d, truth.curves[d], s))


def _pick_showcase(eng, good, train_end, truth) -> dict[str, str]:
    test = good[good["date"] > train_end]
    counts = test.groupby("isin").size()
    alive_end = {i for i, m in eng.meta.items() if m.bond.maturity_date > good["date"].max()}
    counts = counts[counts.index.isin(alive_end)]
    out = {}
    if len(counts):
        out["liquid"] = str(counts.idxmax())
        sparse = counts[(counts >= 3) & (counts <= 8)]
        if len(sparse):
            out["sparse"] = str(sparse.sort_values().index[len(sparse) // 2])
    traded = set(good["isin"])
    never = sorted(i for i in alive_end if i not in traded
                   and eng.meta[i].bond.issue_date <= train_end)
    if never:
        out["never_traded"] = never[0]
    if truth is not None and truth.stress_start is not None:
        # bond whose true spread widened most through the stress window
        di = truth._di
        s0 = di.get(truth.stress_start)
        if s0 is not None:
            s1 = min(s0 + 30, len(truth.dates) - 1)
            jump = truth.log_spread[s1] - truth.log_spread[s0]
            order = np.argsort(-jump)
            for j in order[:40]:
                isin = truth.isins[j]
                if isin in alive_end and isin in counts.index and isin not in out.values():
                    out["stressed_issuer"] = isin
                    break
    return out


def _latency(eng: ValuationEngine, d: date, n: int = 1500) -> dict:
    isins = [i for i, m in eng.meta.items() if m.bond.is_alive(d)]
    lat = []
    for k in range(n):
        isin = isins[k % len(isins)]
        t = time.perf_counter_ns()
        eng.quote(isin, d)
        lat.append((time.perf_counter_ns() - t) / 1e3)
    t = time.perf_counter()
    eng.quote_universe(d)
    uni = time.perf_counter() - t
    lat = np.array(lat)
    return {"quote_latency_us_p50": float(np.percentile(lat, 50)),
            "quote_latency_us_p95": float(np.percentile(lat, 95)),
            "quote_latency_us_p99": float(np.percentile(lat, 99)),
            "universe_valuation_s": uni, "universe_size": len(isins),
            "quotes_per_s": float(1e6 / lat.mean())}


def summarise(scored: pd.DataFrame, snaps: pd.DataFrame, eng: ValuationEngine,
              truth: Truth | None, train_end: date, cfg: EngineConfig) -> dict:
    levels = np.asarray(cfg.levels)
    s = scored.copy()
    s["day"] = [d.toordinal() for d in s["date"]]
    n = len(s)
    out: dict = {"n_scored_trades": n}

    # ----------------------------------------------------------- interval calibration
    n_cal = min(1000, n // 5)
    split_q = {l: float(np.quantile(s["score"].iloc[:n_cal], min(1.0, math.ceil((n_cal + 1) * l) / n_cal)))
               for l in levels}
    post = s.iloc[n_cal:]
    cal = []
    for l in levels:
        tag = int(l * 100)
        ours = 1 - post[f"miss{tag}"]
        gauss = (post["score"] <= norm.ppf(0.5 + l / 2)).astype(float)
        split = (post["score"] <= split_q[l]).astype(float)
        lo, hi = M.block_bootstrap_ci(ours.to_numpy(), post["day"].to_numpy())
        cal.append({"level": float(l), "aci_mondrian": float(ours.mean()), "aci_ci95": [lo, hi],
                    "gaussian_model": float(gauss.mean()), "split_conformal_static": float(split.mean())})
    out["calibration"] = cal
    out["calibration_note"] = f"evaluated on {len(post)} prints after the first {n_cal} scored prints"

    per_cat = []
    for c, g in s.groupby("category"):
        T = len(g)
        row = {"bucket": STALENESS_LABELS[c], "n": T}
        for l in (0.8, 0.9, 0.95):
            tag = int(l * 100)
            row[f"cov{tag}"] = float(1 - g[f"miss{tag}"].mean())
            row[f"aci_bound{tag}"] = aci_bound(1 - l, cfg.aci_gamma, T)
        w = _bps(g["mu"] + g["q90"] * g["sigma"]) - _bps(g["mu"] - g["q90"] * g["sigma"])
        row["width90_bps_median"] = float(np.median(w[np.isfinite(w)]))
        per_cat.append(row)
    out["coverage_by_staleness"] = per_cat

    # stress vs calm
    if truth is not None and truth.stress_start is not None:
        ss = truth.stress_start.toordinal()
        win = (s["day"] >= ss) & (s["day"] < ss + 90)
        reg = []
        for name, m in (("stress_90d", win), ("calm", ~win)):
            g = s[m]
            if len(g) == 0:
                continue
            reg.append({"regime": name, "n": int(len(g)),
                        "aci_cov90": float(1 - g["miss90"].mean()),
                        "gaussian_cov90": float((g["score"] <= norm.ppf(0.95)).mean()),
                        "split_cov90": float((g["score"] <= split_q[0.9]).mean())})
        out["coverage_by_regime"] = reg

    # proper scores at 90%
    lo = s["mu"] - s["q90"] * s["sigma"]
    hi = s["mu"] + s["q90"] * s["sigma"]
    fin = np.isfinite(lo) & np.isfinite(hi)
    out["interval_score90_bps"] = float(np.mean(M.interval_score(_bps(s["x"][fin]), _bps(lo[fin]), _bps(hi[fin]), 0.1)))
    out["gaussian_crps_logspread"] = float(np.mean(M.crps_gaussian(s["x"], s["mu"], s["sigma_raw"])))
    out["pit_hist"] = np.histogram(norm.cdf((s["x"] - s["mu"]) / s["sigma_raw"]), bins=10, range=(0, 1))[0].tolist()

    # ----------------------------------------------------------- point accuracy vs next print
    err = {}
    for name, col in (("model", "mu"), ("matrix", "matrix_x"), ("last_spread", "last_x")):
        e = np.abs(_bps(s[col]) - _bps(s["x"]))
        err[name] = e
    ok = np.isfinite(err["matrix"]) & np.isfinite(err["last_spread"])
    acc = {name: {"mae_bps": float(e[ok].mean()), "median_ae_bps": float(np.median(e[ok]))} for name, e in err.items()}
    acc["dm_model_vs_matrix"] = M.diebold_mariano(err["model"][ok].to_numpy(), err["matrix"][ok].to_numpy(), s["day"][ok].to_numpy())
    acc["dm_model_vs_last"] = M.diebold_mariano(err["model"][ok].to_numpy(), err["last_spread"][ok].to_numpy(), s["day"][ok].to_numpy())
    by_bucket = []
    for c, g in s[ok].groupby("category"):
        by_bucket.append({"bucket": STALENESS_LABELS[c], "n": int(len(g)),
                          **{f"{k}_mae_bps": float(v[g.index].mean()) for k, v in err.items()}})
    acc["by_staleness"] = by_bucket
    out["next_trade_accuracy"] = acc

    # ----------------------------------------------------------- truth (fair value) accuracy
    if truth is not None and not snaps.empty:
        sn = snaps.dropna(subset=["true_price"]).copy()
        fv = {}
        for name, col in (("model", "clean_price"), ("matrix", "matrix_price"), ("last_spread", "last_price")):
            e = (sn[col] - sn["true_price"]).abs()
            fv[name] = {"mae_price": float(e.mean()), "p95_abs_price_err": float(e.quantile(0.95)),
                        "mae_spread_bps": float(np.abs(_bps(sn[col.replace("clean_price", "x").replace("_price", "_x")]) - _bps(sn["true_x"])).mean())}
        for l in (80, 90, 95):
            lo_hi = np.array(sn[f"fair_ci_{l}"].tolist())
            fv[f"fair_ci{l}_coverage"] = float(((sn["true_price"] >= lo_hi[:, 0]) & (sn["true_price"] <= lo_hi[:, 1])).mean())
        lo_hi = np.array(sn["fair_ci_90"].tolist())
        fv["fair_ci90_median_width_price"] = float(np.median(lo_hi[:, 1] - lo_hi[:, 0]))
        fv["valuations"] = int(len(sn))
        by_b = []
        for b, g in sn.groupby("staleness_bucket"):
            lh = np.array(g["fair_ci_90"].tolist())
            by_b.append({"bucket": b, "n": int(len(g)),
                         "model_mae_price": float((g["clean_price"] - g["true_price"]).abs().mean()),
                         "matrix_mae_price": float((g["matrix_price"] - g["true_price"]).abs().mean()),
                         "last_mae_price": float((g["last_price"] - g["true_price"]).abs().mean()),
                         "fair_ci90_coverage": float(((g["true_price"] >= lh[:, 0]) & (g["true_price"] <= lh[:, 1])).mean())})
        fv["by_staleness"] = by_b
        out["fair_value_accuracy"] = fv
    return out
