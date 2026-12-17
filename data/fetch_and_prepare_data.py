"""Fetch real PJM East hourly load + Open-Meteo historical weather and merge them.

Sources (no API keys required):
  * Load: PJM Interconnection "PJME" (PJM East) hourly load in MW, as published in
    the public Hourly Energy Consumption dataset mirrored on GitHub:
    https://github.com/panambY/Hourly_Energy_Consumption (data/PJME_hourly.csv)
    Fallback mirror: https://github.com/archd3sai/Hourly-Energy-Consumption-Prediction
  * Weather: Open-Meteo Historical Weather (ERA5 reanalysis) archive API
    https://archive-api.open-meteo.com/v1/archive

Weather is a weighted average over four PJM East load centers (Philadelphia,
Newark, Baltimore, Washington DC), approximating where demand is concentrated.

Output: data/processed_load_weather.parquet (hourly, local US/Eastern wall-clock time).

If you have no network access, drop `PJME_hourly.csv` (columns: Datetime, PJME_MW)
into data/raw/ and the script will use it; weather still requires Open-Meteo.

Usage:
    python data/fetch_and_prepare_data.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent
RAW_DIR = DATA_DIR / "raw"
OUT_PATH = DATA_DIR / "processed_load_weather.parquet"

LOAD_URLS = [
    "https://raw.githubusercontent.com/panambY/Hourly_Energy_Consumption/master/data/PJME_hourly.csv",
    "https://raw.githubusercontent.com/archd3sai/Hourly-Energy-Consumption-Prediction/master/PJME_hourly.csv",
]
LOAD_FILE = RAW_DIR / "PJME_hourly.csv"

# Analysis window: ~4.6 years of the most recent data available in the mirror.
START_DATE = "2014-01-01"
END_DATE = "2018-08-02"

# PJM East load centers with approximate demand weights (metro population share).
LOAD_CENTERS = {
    "Philadelphia": (39.9526, -75.1652, 0.35),
    "Newark": (40.7357, -74.1724, 0.25),
    "Baltimore": (39.2904, -76.6122, 0.20),
    "Washington DC": (38.9072, -77.0369, 0.20),
}
WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "apparent_temperature",
    "wind_speed_10m",
    "shortwave_radiation",
]
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
LOCAL_TZ = "America/New_York"


def download_load() -> pd.DataFrame:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if not LOAD_FILE.exists():
        last_err = None
        for url in LOAD_URLS:
            try:
                print(f"Downloading load data: {url}")
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                if not r.text.startswith("Datetime"):
                    raise ValueError("unexpected file format")
                LOAD_FILE.write_text(r.text)
                break
            except Exception as exc:  # try next mirror
                last_err = exc
                print(f"  failed: {exc}")
        else:
            sys.exit(
                f"Could not download PJME load data ({last_err}). Place PJME_hourly.csv "
                f"(columns Datetime,PJME_MW) in {RAW_DIR} and re-run."
            )
    df = pd.read_csv(LOAD_FILE, parse_dates=["Datetime"])
    df = df.rename(columns={"Datetime": "timestamp", "PJME_MW": "load_mw"})
    # Fall-back DST hours appear twice in the source; average them.
    df = df.groupby("timestamp", as_index=False)["load_mw"].mean().sort_values("timestamp")
    return df


def fetch_weather() -> pd.DataFrame:
    frames = []
    for name, (lat, lon, w) in LOAD_CENTERS.items():
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": START_DATE,
            "end_date": END_DATE,
            "hourly": ",".join(WEATHER_VARS),
            "timezone": "GMT",
            "wind_speed_unit": "kmh",
        }
        for attempt in range(4):
            try:
                print(f"Fetching Open-Meteo archive weather for {name}")
                r = requests.get(ARCHIVE_URL, params=params, timeout=120)
                r.raise_for_status()
                break
            except Exception as exc:
                if attempt == 3:
                    sys.exit(f"Open-Meteo archive request failed for {name}: {exc}")
                time.sleep(5 * (attempt + 1))
        h = r.json()["hourly"]
        wdf = pd.DataFrame(h)
        wdf["time"] = pd.to_datetime(wdf["time"], utc=True)
        wdf["weight"] = w
        frames.append(wdf)

    allw = pd.concat(frames)
    num = WEATHER_VARS
    allw[num] = allw[num].mul(allw["weight"], axis=0)
    agg = allw.groupby("time")[num + ["weight"]].sum()
    agg[num] = agg[num].div(agg["weight"], axis=0)
    agg = agg.drop(columns="weight").reset_index()
    # Convert UTC -> local wall-clock to match the PJM load timestamps.
    agg["timestamp"] = agg["time"].dt.tz_convert(LOCAL_TZ).dt.tz_localize(None)
    agg = agg.drop(columns="time").groupby("timestamp", as_index=False).mean()
    return agg.rename(
        columns={
            "temperature_2m": "temp_c",
            "relative_humidity_2m": "humidity",
            "apparent_temperature": "apparent_temp_c",
            "wind_speed_10m": "wind_speed_kmh",
            "shortwave_radiation": "solar_wm2",
        }
    )


def main() -> None:
    load = download_load()
    load = load[(load["timestamp"] >= START_DATE) & (load["timestamp"] < pd.Timestamp(END_DATE) + pd.Timedelta(days=1))]
    weather = fetch_weather()
    df = load.merge(weather, on="timestamp", how="inner").sort_values("timestamp")
    df = df.dropna().reset_index(drop=True)
    # Basic sanity filter on obviously corrupt meter values (none expected in PJME).
    df = df[(df["load_mw"] > 10_000) & (df["load_mw"] < 70_000)]
    for c in ["temp_c", "humidity", "apparent_temp_c", "wind_speed_kmh", "solar_wm2"]:
        df[c] = df[c].astype("float32").round(2)
    df["load_mw"] = df["load_mw"].astype("float32")
    df.to_parquet(OUT_PATH, index=False)
    print(
        f"Wrote {OUT_PATH} with {len(df):,} rows, "
        f"{df['timestamp'].min()} -> {df['timestamp'].max()} "
        f"({OUT_PATH.stat().st_size / 1e6:.2f} MB)"
    )


if __name__ == "__main__":
    main()
