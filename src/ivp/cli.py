"""Command-line entry point: ``ivp <command>``."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


def _simulate(out: Path, seed: int, stress: bool, issuers: int, days: int) -> Path:
    from ivp.data.simulator import SimConfig, simulate

    cfg = SimConfig(seed=seed, stress=stress, n_issuers=issuers, n_days=days)
    return simulate(cfg).write(out)


def _fmt_pct(x: float) -> str:
    return f"{100 * x:5.1f}%"


def print_summary(s: dict) -> None:
    line = "-" * 74
    print(line)
    print("ILLIQUID BOND VALUATION - walk-forward backtest")
    d = s["data"]
    print(f"universe: {d['bonds']} bonds / {d['issuers']} issuers / {d['trades']} prints "
          f"(train <= {d['train_end']}, {d['test_days']} test days, {s['n_scored_trades']} scored prints)")
    print(line)
    print("calibration of next-print prediction intervals")
    print(f"  {'level':>6} {'ACI (ours)':>11} {'95% CI':>17} {'Gaussian':>9} {'static CP':>10}")
    for r in s["calibration"]:
        lo, hi = r["aci_ci95"]
        print(f"  {_fmt_pct(r['level'])} {_fmt_pct(r['aci_mondrian']):>11} "
              f"{_fmt_pct(lo)}-{_fmt_pct(hi):>8} {_fmt_pct(r['gaussian_model']):>9} {_fmt_pct(r['split_conformal_static']):>10}")
    for r in s.get("coverage_by_regime", []):
        print(f"  regime {r['regime']:<11} n={r['n']:<5} 90% cov: ACI {_fmt_pct(r['aci_cov90'])} | "
              f"Gaussian {_fmt_pct(r['gaussian_cov90'])} | static CP {_fmt_pct(r['split_cov90'])}")
    print("  by staleness:", ", ".join(f"{r['bucket']} {_fmt_pct(r['cov90'])} (n={r['n']})"
                                       for r in s["coverage_by_staleness"]))
    a = s["next_trade_accuracy"]
    print(line)
    print("next-print spread error (bps)       MAE    median")
    for k in ("model", "matrix", "last_spread"):
        print(f"  {k:<32}{a[k]['mae_bps']:7.2f} {a[k]['median_ae_bps']:8.2f}")
    print(f"  Diebold-Mariano model vs matrix: stat={a['dm_model_vs_matrix']['dm_stat']:.2f} "
          f"p={a['dm_model_vs_matrix']['p_value']:.1e}; vs last: stat={a['dm_model_vs_last']['dm_stat']:.2f} "
          f"p={a['dm_model_vs_last']['p_value']:.1e}")
    fv = s.get("fair_value_accuracy")
    if fv:
        print(line)
        print(f"fair value vs ground truth ({fv['valuations']} valuations)   MAE (Rs/100)   p95")
        for k in ("model", "matrix", "last_spread"):
            print(f"  {k:<44}{fv[k]['mae_price']:7.3f} {fv[k]['p95_abs_price_err']:7.3f}")
        print(f"  fair-value CI coverage: 80% {_fmt_pct(fv['fair_ci80_coverage'])}, "
              f"90% {_fmt_pct(fv['fair_ci90_coverage'])}, 95% {_fmt_pct(fv['fair_ci95_coverage'])}")
    p = s["performance"]
    print(line)
    print(f"performance: fit {p['fit_s']:.2f}s | ingest {p['ingest_trades_per_s']:.0f} prints/s | quote p50 "
          f"{p['quote_latency_us_p50'] / 1e3:.2f}ms p99 {p['quote_latency_us_p99'] / 1e3:.2f}ms | universe "
          f"({p['universe_size']} bonds) {p['universe_valuation_s'] * 1e3:.0f}ms")
    print(line)


def cmd_run(args: argparse.Namespace) -> int:
    from ivp.evaluation.backtest import run_backtest
    from ivp.evaluation.report import _clean, write_report

    t0 = time.perf_counter()
    data = Path(args.data)
    if not (data / "trades.csv").exists():
        print(f"[data] {data} has no trades.csv -> simulating market (seed={args.seed})")
        _simulate(data, args.seed, not args.no_stress, args.issuers, args.days)
    res = run_backtest(data, train_frac=args.train_frac)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(_clean(res["summary"]), indent=2))
    res["valuations"].to_csv(out / "valuations.csv", index=False)
    res["scored"].to_csv(out / "scored_prints.csv", index=False)
    rep = write_report(res, out)
    print_summary(res["summary"])
    print(f"artifacts: {out / 'metrics.json'}, {out / 'valuations.csv'}, {rep}")
    print(f"total wall time {time.perf_counter() - t0:.1f}s")
    return 0


def cmd_simulate(args: argparse.Namespace) -> int:
    p = _simulate(Path(args.out), args.seed, not args.no_stress, args.issuers, args.days)
    print(f"wrote simulated market to {p}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    """Re-run the full pipeline on independently seeded markets (out-of-sample generalisation)."""
    from ivp.evaluation.backtest import run_backtest
    from ivp.evaluation.report import _clean

    rows = []
    base = Path(args.workdir)
    for seed in args.seeds:
        d = base / f"seed_{seed}"
        if not (d / "trades.csv").exists():
            _simulate(d, seed, True, args.issuers, args.days)
        s = run_backtest(d, verbose=False)["summary"]
        cal = {r["level"]: r["aci_mondrian"] for r in s["calibration"]}
        gau = {r["level"]: r["gaussian_model"] for r in s["calibration"]}
        stress = next((r for r in s.get("coverage_by_regime", []) if r["regime"] == "stress_90d"), {})
        rows.append({
            "seed": seed, "aci_cov90": cal[0.9], "aci_cov95": cal[0.95], "gauss_cov90": gau[0.9],
            "stress_aci_cov90": stress.get("aci_cov90"), "stress_gauss_cov90": stress.get("gaussian_cov90"),
            "mae_bps_model": s["next_trade_accuracy"]["model"]["mae_bps"],
            "mae_bps_matrix": s["next_trade_accuracy"]["matrix"]["mae_bps"],
            "mae_bps_last": s["next_trade_accuracy"]["last_spread"]["mae_bps"],
            "fv_mae_model": s["fair_value_accuracy"]["model"]["mae_price"],
            "fv_mae_matrix": s["fair_value_accuracy"]["matrix"]["mae_price"],
            "fair_ci90_cov": s["fair_value_accuracy"]["fair_ci90_coverage"],
        })
        print(f"seed {seed}: " + ", ".join(f"{k}={v:.4f}" for k, v in rows[-1].items() if k != "seed" and v is not None))
    df = pd.DataFrame(rows)
    agg = df.drop(columns="seed").agg(["mean", "std", "min", "max"]).T
    print(agg.to_string(float_format=lambda v: f"{v:.4f}"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "robustness.json").write_text(json.dumps(_clean({"per_seed": rows, "aggregate": agg.to_dict()}), indent=2))
    return 0


def cmd_quote(args: argparse.Namespace) -> int:
    from ivp.data.loader import load_dir
    from ivp.model.engine import ValuationEngine

    data = load_dir(args.data)
    as_of = date.fromisoformat(args.as_of) if args.as_of else data.trading_dates[-1]
    dates = data.trading_dates
    eng = ValuationEngine(data).fit(dates[int(0.35 * len(dates))])
    eng.ingest(data.trades[data.trades["date"] <= as_of])
    print(json.dumps(eng.quote(args.isin, as_of).to_dict(), indent=2))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from ivp.api.server import create_app

    uvicorn.run(create_app(args.data), host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="ivp", description="Illiquid bond valuation engine")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="simulate (if needed) + walk-forward backtest + report")
    r.add_argument("--data", default="data/sample")
    r.add_argument("--out", default="reports")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--issuers", type=int, default=120)
    r.add_argument("--days", type=int, default=520)
    r.add_argument("--train-frac", type=float, default=0.35)
    r.add_argument("--no-stress", action="store_true")
    r.set_defaults(fn=cmd_run)

    s = sub.add_parser("simulate", help="write a synthetic market with ground truth")
    s.add_argument("--out", default="data/sample")
    s.add_argument("--seed", type=int, default=7)
    s.add_argument("--issuers", type=int, default=120)
    s.add_argument("--days", type=int, default=520)
    s.add_argument("--no-stress", action="store_true")
    s.set_defaults(fn=cmd_simulate)

    b = sub.add_parser("bench", help="multi-seed out-of-sample robustness study")
    b.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 42, 99, 2024])
    b.add_argument("--workdir", default="data/bench")
    b.add_argument("--out", default="reports")
    b.add_argument("--issuers", type=int, default=120)
    b.add_argument("--days", type=int, default=520)
    b.set_defaults(fn=cmd_bench)

    q = sub.add_parser("quote", help="value one bond as of a date")
    q.add_argument("--data", default="data/sample")
    q.add_argument("--isin", required=True)
    q.add_argument("--as-of")
    q.set_defaults(fn=cmd_quote)

    v = sub.add_parser("serve", help="HTTP API (FastAPI)")
    v.add_argument("--data", default="data/sample")
    v.add_argument("--host", default="0.0.0.0")
    v.add_argument("--port", type=int, default=8000)
    v.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    np.seterr(over="ignore")
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
