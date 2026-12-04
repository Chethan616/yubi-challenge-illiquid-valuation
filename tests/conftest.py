"""Shared fixtures: one small simulated market (with a stress regime), fitted once per session."""

from __future__ import annotations

from pathlib import Path

import pytest

from ivp.data.loader import load_dir
from ivp.data.simulator import SimConfig, simulate
from ivp.model.engine import ValuationEngine

SMALL = SimConfig(seed=101, n_issuers=50, n_days=300, stress=True, stress_at=0.6)


@pytest.fixture(scope="session")
def market_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("market")
    simulate(SMALL).write(d)
    return d


@pytest.fixture(scope="session")
def data(market_dir):
    return load_dir(market_dir)


@pytest.fixture(scope="session")
def train_end(data):
    return data.trading_dates[int(0.35 * len(data.trading_dates))]


@pytest.fixture()
def engine(data, train_end) -> ValuationEngine:
    """A freshly fitted engine that has ingested the full history (function scope: tests may mutate it)."""
    eng = ValuationEngine(data).fit(train_end)
    eng.ingest(data.trades)
    return eng


@pytest.fixture(scope="session")
def fitted_engine(data, train_end) -> ValuationEngine:
    """Shared read-only engine (do not mutate)."""
    eng = ValuationEngine(data).fit(train_end)
    eng.ingest(data.trades)
    return eng
