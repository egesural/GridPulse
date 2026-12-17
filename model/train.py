"""Train GridPulse P10/P50/P90 XGBoost quantile models with CQR calibration.

Pipeline
  1. Load data/processed_load_weather.parquet (real PJM East load + Open-Meteo weather).
  2. Engineer weather + calendar features (model/features.py). No lagged load is used.
  3. Strict chronological split: train = earliest 70%, calibration = next 15%,
     test = most recent 15%.
  4. Fit three XGBoost quantile regressors (alpha = 0.10, 0.50, 0.90) on train only.
  5. Conformalized Quantile Regression (Romano et al., 2019) on the calibration split:
     widen/narrow the [P10, P90] band by a single offset so nominal 80% coverage holds.
  6. Evaluate on the untouched test split and write artifacts + evaluation_report.json.

Usage:
    python model/train.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model.features import FEATURES, WEATHER_INPUTS, build_features, is_us_holiday  # noqa: E402

DATA_PATH = ROOT / "data" / "processed_load_weather.parquet"
MODEL_DIR = ROOT / "model"
MODEL_VERSION = "1.0.0"
REGION = "PJM East (PJME) — Mid-Atlantic U.S."
NOMINAL_COVERAGE = 0.80
QUANTILES = {"p10": 0.10, "p50": 0.50, "p90": 0.90}
SEED = 42

XGB_PARAMS = dict(
    n_estimators=700,
    learning_rate=0.04,
    max_depth=7,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    tree_method="hist",
    objective="reg:quantileerror",
    random_state=SEED,
    n_jobs=-1,
)

REGIMES = [("Cold tail (<5°C)", -np.inf, 5.0), ("Mild (5–25°C)", 5.0, 25.0), ("Hot tail (>25°C)", 25.0, np.inf)]


def pinball(y: np.ndarray, q: np.ndarray, alpha: float) -> float:
    d = y - q
    return float(np.mean(np.maximum(alpha * d, (alpha - 1) * d)))


def point_metrics(y: np.ndarray, p50: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict:
    err = y - p50
    return {
        "n_hours": int(len(y)),
        "mae_mw": round(float(np.mean(np.abs(err))), 1),
        "rmse_mw": round(float(np.sqrt(np.mean(err**2))), 1),
        "mape_pct": round(float(np.mean(np.abs(err) / y) * 100), 2),
        "coverage_80": round(float(np.mean((y >= lo) & (y <= hi))), 4),
        "mean_interval_width_mw": round(float(np.mean(hi - lo)), 1),
    }


def likely_cause(row: pd.Series, pct: dict) -> str:
    """Plain-language, rule-based explanation for a large miss."""
    reasons = []
    ts = row["timestamp"]
    if row["is_holiday"]:
        reasons.append("federal holiday (rare in training, behaviour differs by holiday)")
    elif any(is_us_holiday(ts + pd.Timedelta(days=d)) for d in (-1, 1)) or (ts.month == 12 and ts.day >= 24) or (ts.month == 1 and ts.day <= 2):
        reasons.append("holiday-adjacent day (bridge day / Black Friday / year-end period not flagged as a holiday)")
    if row["temp_c"] < pct["temp_c"]["p01"]:
        reasons.append("extreme cold outside the training 1st percentile")
    elif row["temp_c"] > pct["temp_c"]["p99"]:
        reasons.append("extreme heat outside the training 99th percentile")
    if abs(row["temp_delta24"]) >= 8:
        reasons.append(f"sharp {row['temp_delta24']:+.1f}°C 24h swing (front passage)")
    if row["temp_c"] < 5 and not reasons:
        reasons.append("cold-tail regime with sparse training data; heating load is highly nonlinear")
    if row["temp_c"] > 25 and ts.month in (3, 4, 5, 10) and not reasons:
        reasons.append("unseasonable spring/autumn heat; cooling demand ramps differently than in mid-summer")
    if row["temp_c"] > 25 and not reasons:
        reasons.append("hot-tail regime; peak AC demand depends on multi-day heat build-up")
    if not reasons:
        reasons.append("non-weather driver (e.g. outages, economic activity, behaviour) not in features")
    direction = "under-forecast" if row["actual_mw"] > row["p50_mw"] else "over-forecast"
    return f"{direction.capitalize()}: " + "; ".join(reasons)


def main() -> None:
    raw = pd.read_parquet(DATA_PATH)
    df = build_features(raw)
    gaps = (df["timestamp"].diff() != pd.Timedelta(hours=1)).sum() - 1
    print(f"Loaded {len(df):,} hourly rows ({gaps} non-contiguous steps, mostly DST).")

    n = len(df)
    i_train, i_cal = int(n * 0.70), int(n * 0.85)
    train, cal, test = df.iloc[:i_train], df.iloc[i_train:i_cal], df.iloc[i_cal:]
    print(
        f"Train {train.timestamp.min()} → {train.timestamp.max()} ({len(train):,})\n"
        f"Calib {cal.timestamp.min()} → {cal.timestamp.max()} ({len(cal):,})\n"
        f"Test  {test.timestamp.min()} → {test.timestamp.max()} ({len(test):,})"
    )

    Xtr, ytr = train[FEATURES].astype("float32"), train["load_mw"].to_numpy()
    models = {}
    for name, alpha in QUANTILES.items():
        m = xgb.XGBRegressor(quantile_alpha=alpha, **XGB_PARAMS)
        m.fit(Xtr, ytr)
        models[name] = m
        print(f"Trained {name} (alpha={alpha})")

    def predict_raw(frame: pd.DataFrame) -> dict:
        X = frame[FEATURES].astype("float32")
        return {k: m.predict(X).astype(float) for k, m in models.items()}

    # ---- Conformalized Quantile Regression on the calibration split ----
    pc = predict_raw(cal)
    yc = cal["load_mw"].to_numpy()
    scores = np.maximum(pc["p10"] - yc, yc - pc["p90"])
    n_cal = len(scores)
    level = min(1.0, np.ceil((n_cal + 1) * NOMINAL_COVERAGE) / n_cal)
    cqr_offset = float(np.quantile(scores, level, method="higher"))
    raw_cal_cov = float(np.mean((yc >= pc["p10"]) & (yc <= pc["p90"])))
    print(f"CQR offset: {cqr_offset:+.1f} MW (raw calibration coverage {raw_cal_cov:.3f})")

    def predict_cqr(frame: pd.DataFrame) -> dict:
        p = predict_raw(frame)
        lo, hi = p["p10"] - cqr_offset, p["p90"] + cqr_offset
        stacked = np.sort(np.vstack([lo, p["p50"], hi]), axis=0)  # enforce monotone quantiles
        return {"p10": stacked[0], "p50": stacked[1], "p90": stacked[2], "raw": p}

    # ---- Test evaluation ----
    pt = predict_cqr(test)
    yt = test["load_mw"].to_numpy()
    overall = point_metrics(yt, pt["p50"], pt["p10"], pt["p90"])
    overall["pinball_loss_mw"] = {
        k: round(pinball(yt, pt[k], a), 1) for k, a in QUANTILES.items()
    }
    overall["pinball_loss_mean_mw"] = round(float(np.mean(list(overall["pinball_loss_mw"].values()))), 1)
    overall["coverage_80_before_cqr"] = round(
        float(np.mean((yt >= pt["raw"]["p10"]) & (yt <= pt["raw"]["p90"]))), 4
    )
    print(json.dumps(overall, indent=2))

    # Baseline for context: same hour-of-week mean load from training data.
    how = train.assign(how=train.timestamp.dt.day_of_week * 24 + train.timestamp.dt.hour).groupby("how")["load_mw"].mean()
    base = test.timestamp.dt.day_of_week * 24 + test.timestamp.dt.hour
    baseline_mae = float(np.mean(np.abs(yt - how.reindex(base).to_numpy())))

    # ---- Breakdown by temperature regime ----
    regimes = []
    for label, lo_t, hi_t in REGIMES:
        mask = ((test["temp_c"] >= lo_t) & (test["temp_c"] < hi_t)).to_numpy()
        tr_share = float(((train["temp_c"] >= lo_t) & (train["temp_c"] < hi_t)).mean())
        if mask.sum() == 0:
            continue
        r = point_metrics(yt[mask], pt["p50"][mask], pt["p10"][mask], pt["p90"][mask])
        r.update({"regime": label, "train_share_pct": round(tr_share * 100, 1)})
        regimes.append(r)

    # ---- Training distribution stats for OOD detection ----
    feat_stats = {}
    for c in sorted(set(FEATURES) | set(WEATHER_INPUTS)):
        s = train[c].astype(float)
        feat_stats[c] = {
            "min": round(float(s.min()), 3),
            "max": round(float(s.max()), 3),
            "p01": round(float(s.quantile(0.01)), 3),
            "p99": round(float(s.quantile(0.99)), 3),
        }

    # ---- Top 10 worst test misses ----
    res = test[["timestamp", "load_mw", "temp_c", "apparent_temp_c", "humidity", "wind_speed_kmh",
                "solar_wm2", "temp_delta24", "is_holiday", "is_weekend"]].copy()
    res = res.rename(columns={"load_mw": "actual_mw"})
    res["p10_mw"], res["p50_mw"], res["p90_mw"] = pt["p10"], pt["p50"], pt["p90"]
    res["abs_error_mw"] = (res["actual_mw"] - res["p50_mw"]).abs()
    res["error_mw"] = res["actual_mw"] - res["p50_mw"]
    # One row per day so the list shows distinct events rather than 10 hours of the same day.
    worst = (
        res.sort_values("abs_error_mw", ascending=False)
        .assign(day=lambda d: d.timestamp.dt.date)
        .drop_duplicates("day")
        .head(10)
    )
    worst_list = []
    for _, r in worst.iterrows():
        worst_list.append({
            "timestamp": r.timestamp.strftime("%Y-%m-%d %H:%M"),
            "actual_mw": round(float(r.actual_mw), 0),
            "p50_mw": round(float(r.p50_mw), 0),
            "p10_mw": round(float(r.p10_mw), 0),
            "p90_mw": round(float(r.p90_mw), 0),
            "error_mw": round(float(r.error_mw), 0),
            "inside_interval": bool(r.p10_mw <= r.actual_mw <= r.p90_mw),
            "temp_c": round(float(r.temp_c), 1),
            "apparent_temp_c": round(float(r.apparent_temp_c), 1),
            "humidity": round(float(r.humidity), 0),
            "wind_speed_kmh": round(float(r.wind_speed_kmh), 1),
            "temp_delta24": round(float(r.temp_delta24), 1),
            "is_holiday": bool(r.is_holiday),
            "is_weekend": bool(r.is_weekend),
            "likely_cause": likely_cause(r, feat_stats),
        })

    # ---- Uncertainty thresholds & peak-stress reference ----
    widths = pt["p90"] - pt["p10"]
    width_q = {"p33": float(np.quantile(widths, 1 / 3)), "p67": float(np.quantile(widths, 2 / 3))}
    peak_threshold = float(np.quantile(train["load_mw"], 0.95))

    # ---- Save artifacts ----
    for k, m in models.items():
        joblib.dump(m, MODEL_DIR / f"model_{k}.joblib", compress=3)

    metadata = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "region": REGION,
        "load_series": "PJME hourly load (MW), PJM Interconnection via public Hourly Energy Consumption dataset",
        "weather_source": "Open-Meteo Historical Weather API (ERA5), weighted mean of Philadelphia, Newark, Baltimore, Washington DC",
        "load_center": {"name": "Philadelphia, PA (PJM East)", "latitude": 39.9526, "longitude": -75.1652},
        "weather_points": [
            {"name": "Philadelphia", "latitude": 39.9526, "longitude": -75.1652, "weight": 0.35},
            {"name": "Newark", "latitude": 40.7357, "longitude": -74.1724, "weight": 0.25},
            {"name": "Baltimore", "latitude": 39.2904, "longitude": -76.6122, "weight": 0.20},
            {"name": "Washington DC", "latitude": 38.9072, "longitude": -77.0369, "weight": 0.20},
        ],
        "timezone": "America/New_York",
        "features": FEATURES,
        "quantiles": QUANTILES,
        "nominal_coverage": NOMINAL_COVERAGE,
        "cqr_offset_mw": round(cqr_offset, 2),
        "splits": {
            "train": [str(train.timestamp.min()), str(train.timestamp.max()), len(train)],
            "calibration": [str(cal.timestamp.min()), str(cal.timestamp.max()), len(cal)],
            "test": [str(test.timestamp.min()), str(test.timestamp.max()), len(test)],
        },
        "peak_stress_threshold_mw": round(peak_threshold, 1),
        "uncertainty_width_thresholds_mw": {k: round(v, 1) for k, v in width_q.items()},
        "feature_stats": feat_stats,
        "xgb_params": {k: v for k, v in XGB_PARAMS.items() if k != "n_jobs"},
        "xgboost_version": xgb.__version__,
    }
    report = {
        "model_version": MODEL_VERSION,
        "region": REGION,
        "test_period": [str(test.timestamp.min()), str(test.timestamp.max())],
        "test_metrics": overall,
        "baseline_hour_of_week_mae_mw": round(baseline_mae, 1),
        "calibration": {
            "nominal_coverage": NOMINAL_COVERAGE,
            "cqr_offset_mw": round(cqr_offset, 2),
            "calibration_coverage_before_cqr": round(raw_cal_cov, 4),
        },
        "regime_breakdown": regimes,
        "worst_misses": worst_list,
    }
    (MODEL_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (MODEL_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(regimes, indent=2))
    print(f"Baseline (hour-of-week mean) MAE: {baseline_mae:.0f} MW")
    print("Saved artifacts to", MODEL_DIR)


if __name__ == "__main__":
    main()
