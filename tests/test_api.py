"""Smoke tests for the GridPulse API (runs the app in-process with the committed artifacts)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from server.main import app  # noqa: E402

HOT_HOUR = {
    "timestamp": "2018-07-02T17:00:00",
    "temperature_c": 33.0,
    "relative_humidity": 50,
    "wind_speed_kmh": 8,
    "shortwave_radiation_wm2": 600,
    "apparent_temperature_c": 37.0,
}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert all(body["artifacts"].values())


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    assert "PJM" in body["region"]
    m = body["test_metrics"]
    for k in ("mae_mw", "rmse_mw", "mape_pct", "coverage_80", "pinball_loss_mean_mw"):
        assert k in m
    assert 0.7 <= m["coverage_80"] <= 0.9, "CQR should keep test coverage near the 80% target"
    assert len(body["regime_breakdown"]) == 3
    assert len(body["worst_misses"]) == 10


def test_predict(client):
    r = client.post("/predict", json=HOT_HOUR)
    assert r.status_code == 200
    b = r.json()
    assert b["p10_mw"] <= b["p50_mw"] <= b["p90_mw"]
    assert b["interval_width_mw"] == pytest.approx(b["p90_mw"] - b["p10_mw"], abs=0.2)
    assert b["uncertainty_level"] in {"Low", "Moderate", "High"}
    assert isinstance(b["ood_warnings"], list)
    assert b["peak_stress_risk"] > 0
    assert b["shap_contributions"], "SHAP contributions must be returned"
    # SHAP additivity: base value + contributions == raw P50 prediction.
    total = b["base_value_mw"] + sum(c["contribution_mw"] for c in b["shap_contributions"])
    assert total == pytest.approx(b["p50_mw"], abs=5)


def test_predict_ood_flags_extreme_cold(client):
    cold = dict(HOT_HOUR, timestamp="2018-01-05T07:00:00", temperature_c=-30.0,
                apparent_temperature_c=-38.0, shortwave_radiation_wm2=0)
    b = client.post("/predict", json=cold).json()
    assert b["ood_warnings"]
    assert b["uncertainty_level"] == "High"


def test_predict_validation(client):
    bad = dict(HOT_HOUR, relative_humidity=150)
    assert client.post("/predict", json=bad).status_code == 422


def test_predict_batch(client):
    df = pd.read_parquet(ROOT / "data" / "processed_load_weather.parquet").tail(72)
    records = [
        {
            "timestamp": r.timestamp.strftime("%Y-%m-%dT%H:%M:%S"),
            "temperature_c": float(r.temp_c),
            "relative_humidity": float(r.humidity),
            "wind_speed_kmh": float(r.wind_speed_kmh),
            "shortwave_radiation_wm2": float(r.solar_wm2),
            "apparent_temperature_c": float(r.apparent_temp_c),
        }
        for r in df.itertuples()
    ]
    r = client.post("/predict-batch", json={"records": records, "context_hours": 24, "include_hourly_shap": True})
    assert r.status_code == 200
    b = r.json()
    assert len(b["forecasts"]) == 48
    for f in b["forecasts"]:
        assert f["p10_mw"] <= f["p50_mw"] <= f["p90_mw"]
        assert f["shap"]["contributions"]
    assert b["peak"]["p50_mw"] == max(f["p50_mw"] for f in b["forecasts"])
    assert b["peak_shap"]["contributions"]
    # Calibrated band should contain most actual values in this real test window.
    actual = df.tail(48)["load_mw"].to_numpy()
    inside = sum(f["p10_mw"] <= a <= f["p90_mw"] for f, a in zip(b["forecasts"], actual))
    assert inside / 48 >= 0.5
