"""HTTP helpers: GridPulse API calls, live Open-Meteo forecast, and offline fallback data."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "processed_load_weather.parquet"
TIMEOUT = 60
HOURLY_VARS = ["temperature_2m", "relative_humidity_2m", "apparent_temperature", "wind_speed_10m", "shortwave_radiation"]


class ApiError(RuntimeError):
    pass


def _get(path: str) -> dict:
    try:
        r = requests.get(f"{API_URL}{path}", timeout=TIMEOUT)
    except requests.RequestException as exc:
        raise ApiError(f"Cannot reach the GridPulse API at {API_URL}. Is the server running?") from exc
    if r.status_code != 200:
        raise ApiError(f"API error {r.status_code} on {path}: {r.text[:300]}")
    return r.json()


def _post(path: str, payload: dict) -> dict:
    try:
        r = requests.post(f"{API_URL}{path}", json=payload, timeout=TIMEOUT)
    except requests.RequestException as exc:
        raise ApiError(f"Cannot reach the GridPulse API at {API_URL}. Is the server running?") from exc
    if r.status_code != 200:
        raise ApiError(f"API error {r.status_code} on {path}: {r.text[:300]}")
    return r.json()


def health() -> dict:
    return _get("/health")


def model_info() -> dict:
    return _get("/model-info")


def predict(record: dict) -> dict:
    return _post("/predict", record)


def predict_batch(records: list[dict], context_hours: int, include_hourly_shap: bool = True) -> dict:
    return _post(
        "/predict-batch",
        {"records": records, "context_hours": context_hours, "include_hourly_shap": include_hourly_shap},
    )


def _records_from_frame(df: pd.DataFrame) -> list[dict]:
    return [
        {
            "timestamp": pd.Timestamp(r.timestamp).strftime("%Y-%m-%dT%H:%M:%S"),
            "temperature_c": float(r.temp_c),
            "relative_humidity": float(r.humidity),
            "wind_speed_kmh": float(r.wind_speed_kmh),
            "shortwave_radiation_wm2": float(r.solar_wm2),
            "apparent_temperature_c": float(r.apparent_temp_c),
        }
        for r in df.itertuples()
    ]


def fetch_live_forecast(weather_points: list[dict], horizon_hours: int = 48) -> tuple[list[dict], int, pd.Timestamp]:
    """Live hourly forecast from Open-Meteo, weighted across the PJM East load centres.

    Returns (records, context_hours, forecast_start). The first `context_hours` records are the
    past ~24 h of observed/modelled weather used only for rolling features.
    """
    params = {
        "latitude": ",".join(str(p["latitude"]) for p in weather_points),
        "longitude": ",".join(str(p["longitude"]) for p in weather_points),
        "hourly": ",".join(HOURLY_VARS),
        "timezone": "America/New_York",
        "past_days": 1,
        "forecast_days": 3,
        "wind_speed_unit": "kmh",
    }
    r = requests.get(FORECAST_URL, params=params, timeout=20)
    r.raise_for_status()
    payload = r.json()
    if isinstance(payload, dict):
        payload = [payload]
    frames = []
    for p, loc in zip(weather_points, payload):
        f = pd.DataFrame(loc["hourly"])
        f["w"] = p["weight"]
        frames.append(f)
    allw = pd.concat(frames)
    allw[HOURLY_VARS] = allw[HOURLY_VARS].mul(allw["w"], axis=0)
    agg = allw.groupby("time")[HOURLY_VARS + ["w"]].sum()
    agg[HOURLY_VARS] = agg[HOURLY_VARS].div(agg["w"], axis=0)
    agg = agg.reset_index().dropna()
    agg["timestamp"] = pd.to_datetime(agg["time"])
    agg = agg.drop_duplicates("timestamp").sort_values("timestamp")
    agg = agg.rename(
        columns={
            "temperature_2m": "temp_c",
            "relative_humidity_2m": "humidity",
            "apparent_temperature": "apparent_temp_c",
            "wind_speed_10m": "wind_speed_kmh",
            "shortwave_radiation": "solar_wm2",
        }
    )
    now_local = pd.Timestamp.now(tz="America/New_York").tz_localize(None).floor("h")
    ctx = agg[(agg.timestamp < now_local) & (agg.timestamp >= now_local - pd.Timedelta(hours=24))]
    fut = agg[agg.timestamp >= now_local].head(horizon_hours)
    if len(fut) < 12:
        raise ApiError("Open-Meteo returned too few forecast hours")
    frame = pd.concat([ctx, fut])
    return _records_from_frame(frame), len(ctx), now_local


def load_history() -> Optional[pd.DataFrame]:
    if not DATA_PATH.exists():
        return None
    return pd.read_parquet(DATA_PATH)


def fallback_window(horizon_hours: int = 48) -> tuple[list[dict], int, pd.DataFrame]:
    """Latest 48 h of the held-out test set (+24 h weather context) with actual load for comparison."""
    df = load_history()
    if df is None:
        raise ApiError(f"Offline fallback data not found at {DATA_PATH}")
    window = df.tail(horizon_hours + 24)
    actuals = window.tail(horizon_hours)[["timestamp", "load_mw"]].reset_index(drop=True)
    return _records_from_frame(window), 24, actuals


def history_hour(ts: pd.Timestamp) -> tuple[dict, dict]:
    """A real historical hour (weather + actual load) plus its 24h rolling-temperature context."""
    df = load_history()
    if df is None:
        raise ApiError(f"Historical data not found at {DATA_PATH}")
    df = df.set_index("timestamp")
    if ts not in df.index:
        ts = df.index[df.index.get_indexer([ts], method="nearest")[0]]
    past = df.loc[ts - pd.Timedelta(hours=23): ts, "temp_c"]
    prev = df["temp_c"].get(ts - pd.Timedelta(hours=24))
    row = df.loc[ts]
    rec = {
        "timestamp": ts.strftime("%Y-%m-%dT%H:%M:%S"),
        "temperature_c": float(row.temp_c),
        "relative_humidity": float(row.humidity),
        "wind_speed_kmh": float(row.wind_speed_kmh),
        "shortwave_radiation_wm2": float(row.solar_wm2),
        "apparent_temperature_c": float(row.apparent_temp_c),
        "temp_rolling_24h_mean_c": float(past.mean()),
        "temp_change_24h_c": float(row.temp_c - prev) if prev is not None else 0.0,
    }
    return rec, {"actual_mw": float(row.load_mw), "timestamp": ts}
