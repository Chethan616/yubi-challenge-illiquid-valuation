"""HTTP API. The engine is fitted once at start-up. Quotes are read-only and cheap
(sub-millisecond); ingestion is serialised behind a lock (single writer, many readers)."""

from __future__ import annotations

import threading
from datetime import date

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ivp.bondmath import Bond
from ivp.data.loader import load_dir
from ivp.data.universe import SECTORS, SENIORITIES
from ivp.model.engine import ValuationEngine


class TradeIn(BaseModel):
    trade_id: str
    date: date
    isin: str
    clean_price: float = Field(gt=0)
    notional_cr: float = Field(gt=0, description="face amount traded, INR crore")


class TermSheet(BaseModel):
    isin: str
    issuer_id: str
    sector: str = Field(description=f"one of {list(SECTORS)}")
    seniority: str = Field(description=f"one of {list(SENIORITIES)}")
    issue_date: date
    maturity_date: date
    coupon: float = Field(ge=0, lt=1, description="annual rate, e.g. 0.0875")
    frequency: int = 1
    day_count: str = "ACT/365F"
    issue_size_cr: float = 300.0
    rating: str | None = Field(default=None, description="required if the issuer has no published rating")
    as_of: date | None = None


def create_app(data_dir: str, train_frac: float = 0.35) -> FastAPI:
    data = load_dir(data_dir)
    dates = data.trading_dates
    engine = ValuationEngine(data).fit(dates[int(train_frac * len(dates))])
    engine.ingest(data.trades)
    lock = threading.Lock()
    app = FastAPI(title="Illiquid Bond Valuation API", version="1.0.0")

    def _as_of(d: date | None) -> date:
        return d or dates[-1]

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "bonds": len(engine.meta), "horizon": str(date.fromordinal(engine.horizon[0])),
                "hyperparams": engine.hp.to_dict()}

    @app.get("/v1/quote/{isin}")
    def quote(isin: str, as_of: date | None = None) -> dict:
        try:
            return engine.quote(isin, _as_of(as_of)).to_dict()
        except KeyError as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.post("/v1/quote/term-sheet")
    def quote_term_sheet(ts: TermSheet) -> dict:
        """Price a bond that has never traded (e.g. a private placement)."""
        if ts.sector not in SECTORS or ts.seniority not in SENIORITIES:
            raise HTTPException(422, "unknown sector or seniority")
        try:
            bond = Bond(ts.isin, ts.issue_date, ts.maturity_date, ts.coupon, ts.frequency, ts.day_count)
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        as_of = _as_of(ts.as_of)
        with lock:
            if ts.isin in engine.meta and engine.bond_count.get(ts.isin):
                raise HTTPException(409, "isin already exists with trade history")
            if engine.data.rating_notch(ts.issuer_id, as_of) is None:
                if ts.rating is None:
                    raise HTTPException(422, "issuer has no published rating; supply `rating`")
                try:
                    engine.data.publish_rating(ts.issuer_id, as_of, ts.rating)
                except ValueError as e:
                    raise HTTPException(422, str(e)) from e
            engine.register_bond(bond, ts.issuer_id, ts.sector, ts.seniority, ts.issue_size_cr)
        try:
            return engine.quote(ts.isin, as_of).to_dict()
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    @app.get("/v1/universe")
    def universe(as_of: date | None = None, limit: int = 500) -> list[dict]:
        df = engine.quote_universe(_as_of(as_of)).drop(columns=["x", "sigma_fair"], errors="ignore")
        return df.head(limit).to_dict("records")

    @app.post("/v1/trades")
    def ingest(trades: list[TradeIn]) -> dict:
        if not trades:
            return {"applied": 0, "rejected": 0, "duplicates": 0}
        with lock:
            return engine.submit(pd.DataFrame([t.model_dump() for t in trades]))

    return app
