"""Feature engineering shared by training (model/train.py) and serving (server/predictor.py).

Only weather and calendar information is used; no lagged load values, so the model
can forecast any future hour from a weather forecast without leaking target data.
"""
from __future__ import annotations

from functools import lru_cache

import holidays
import numpy as np
import pandas as pd

BASE_TEMP_C = 18.3  # 65 °F, the standard U.S. degree-day base

FEATURES = [
    "temp_c",
    "hdd",
    "cdd",
    "apparent_temp_c",
    "humidity",
    "wind_speed_kmh",
    "solar_wm2",
    "temp_roll24_mean",
    "temp_delta24",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
    "is_weekend",
    "is_holiday",
]

FEATURE_LABELS = {
    "temp_c": "Temperature",
    "hdd": "Heating degrees (HDD)",
    "cdd": "Cooling degrees (CDD)",
    "apparent_temp_c": "Feels-like temperature",
    "humidity": "Relative humidity",
    "wind_speed_kmh": "Wind speed",
    "solar_wm2": "Solar radiation",
    "temp_roll24_mean": "24h mean temperature",
    "temp_delta24": "24h temperature change",
    "hour_sin": "Hour of day (sin)",
    "hour_cos": "Hour of day (cos)",
    "dow_sin": "Day of week (sin)",
    "dow_cos": "Day of week (cos)",
    "month_sin": "Month (sin)",
    "month_cos": "Month (cos)",
    "is_weekend": "Weekend",
    "is_holiday": "Federal holiday",
}

# Features that come straight from user / forecast weather input (used for OOD checks).
WEATHER_INPUTS = ["temp_c", "apparent_temp_c", "humidity", "wind_speed_kmh", "solar_wm2", "temp_delta24"]


@lru_cache(maxsize=64)
def _us_holidays(year: int) -> frozenset:
    return frozenset(holidays.US(years=year).keys())


def is_us_holiday(ts: pd.Timestamp) -> int:
    return int(ts.date() in _us_holidays(ts.year))


def add_calendar_features(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    ts = pd.to_datetime(df[ts_col])
    hour = ts.dt.hour
    dow = ts.dt.day_of_week
    month = ts.dt.month
    df["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    df["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12)
    df["is_weekend"] = (dow >= 5).astype(int)
    df["is_holiday"] = [is_us_holiday(t) for t in ts]
    return df


def add_weather_features(df: pd.DataFrame) -> pd.DataFrame:
    df["hdd"] = np.maximum(0.0, BASE_TEMP_C - df["temp_c"])
    df["cdd"] = np.maximum(0.0, df["temp_c"] - BASE_TEMP_C)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """24h rolling mean and 24h change of temperature for a contiguous hourly series.

    Only uses the current and past hours of *weather*, never load.
    For the first 24 hours of a series, the change is measured against the earliest
    available hour (min_periods=1), which is the best available proxy.
    """
    t = df["temp_c"].astype(float)
    df["temp_roll24_mean"] = t.rolling(24, min_periods=1).mean()
    first = t.iloc[0] if len(t) else np.nan
    df["temp_delta24"] = (t - t.shift(24)).fillna(t - first)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Full pipeline for a contiguous, sorted hourly frame with raw weather columns."""
    df = df.sort_values("timestamp").reset_index(drop=True).copy()
    add_weather_features(df)
    add_rolling_features(df)
    add_calendar_features(df)
    return df


def c_to_f(c: float) -> float:
    return c * 9 / 5 + 32
