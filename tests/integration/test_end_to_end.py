"""End-to-end: CLI pipeline and HTTP API."""

import json

import pytest
from fastapi.testclient import TestClient

from ivp.api.server import create_app
from ivp.cli import main


@pytest.mark.slow
def test_cli_run_produces_artifacts(market_dir, tmp_path):
    assert main(["run", "--data", str(market_dir), "--out", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert {"calibration", "next_trade_accuracy", "fair_value_accuracy", "performance"} <= set(m)
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "plotly" in html and "Illiquid Bond Valuation" in html
    assert (tmp_path / "valuations.csv").stat().st_size > 1000


def test_cli_simulate_is_deterministic(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        assert main(["simulate", "--out", str(d), "--seed", "5", "--issuers", "10", "--days", "60"]) == 0
    assert (a / "trades.csv").read_bytes() == (b / "trades.csv").read_bytes()


@pytest.fixture(scope="module")
def client(market_dir):
    return TestClient(create_app(str(market_dir)))


def test_api_health_and_quote(client):
    h = client.get("/health").json()
    assert h["status"] == "ok"
    uni = client.get("/v1/universe", params={"limit": 5}).json()
    assert len(uni) == 5
    q = client.get(f"/v1/quote/{uni[0]['isin']}").json()
    assert q["fair_ci_90"][0] < q["clean_price"] < q["fair_ci_90"][1]
    assert client.get("/v1/quote/NOPE").status_code == 404


def test_api_term_sheet_and_trades(client):
    ts = {"isin": "INEPVTPLACE01", "issuer_id": "API-NEWCO", "sector": "Manufacturing", "seniority": "secured",
          "issue_date": "2023-01-02", "maturity_date": "2029-01-02", "coupon": 0.0875, "rating": "A+"}
    r = client.post("/v1/quote/term-sheet", json=ts)
    assert r.status_code == 200 and r.json()["cold_start"] is True
    bad = client.post("/v1/quote/term-sheet", json={**ts, "isin": "X2", "issuer_id": "API-UNRATED", "rating": None})
    assert bad.status_code == 422
    horizon = client.get("/health").json()["horizon"]
    trade = {"trade_id": "API-T1", "date": horizon, "isin": "INEPVTPLACE01", "clean_price": 99.5, "notional_cr": 10}
    assert client.post("/v1/trades", json=[trade]).json()["applied"] == 1
    assert client.post("/v1/trades", json=[trade]).json()["duplicates"] == 1
    q = client.get("/v1/quote/INEPVTPLACE01").json()
    assert q["bond_trade_count"] == 1 and q["cold_start"] is False
