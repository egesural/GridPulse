"""Model loading, inference, CQR intervals, OOD checks and SHAP explanations."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Iterable, List, Optional

import joblib
import numpy as np
import pandas as pd
import shap

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from model.features import (  # noqa: E402
    FEATURE_LABELS,
    FEATURES,
    add_calendar_features,
    add_weather_features,
    c_to_f,
)

MODEL_DIR = ROOT / "model"

# SHAP values of features that describe one concept are summed for readability.
SHAP_GROUPS = {
    "temperature": (["temp_c", "hdd", "cdd"], "Temperature & degree-days"),
    "apparent_temp_c": (["apparent_temp_c"], "Feels-like temperature"),
    "temp_roll24_mean": (["temp_roll24_mean"], "24h mean temperature"),
    "temp_delta24": (["temp_delta24"], "24h temperature change"),
    "humidity": (["humidity"], "Relative humidity"),
    "wind_speed_kmh": (["wind_speed_kmh"], "Wind speed"),
    "solar_wm2": (["solar_wm2"], "Solar radiation"),
    "hour": (["hour_sin", "hour_cos"], "Hour of day"),
    "dow": (["dow_sin", "dow_cos"], "Day of week"),
    "month": (["month_sin", "month_cos"], "Season (month)"),
    "is_weekend": (["is_weekend"], "Weekend"),
    "is_holiday": (["is_holiday"], "Federal holiday"),
}

OOD_NAMES = {
    "temp_c": ("Temperature", "°C"),
    "apparent_temp_c": ("Feels-like temperature", "°C"),
    "humidity": ("Relative humidity", "%"),
    "wind_speed_kmh": ("Wind speed", "km/h"),
    "solar_wm2": ("Solar radiation", "W/m²"),
    "temp_delta24": ("24h temperature change", "°C"),
}


class Predictor:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model_dir = Path(model_dir)
        self.models = {k: joblib.load(self.model_dir / f"model_{k}.joblib") for k in ("p10", "p50", "p90")}
        self.metadata = json.loads((self.model_dir / "metadata.json").read_text())
        self.report = json.loads((self.model_dir / "evaluation_report.json").read_text())
        self.explainer = shap.TreeExplainer(self.models["p50"])
        self.cqr_offset = float(self.metadata["cqr_offset_mw"])
        self.stats = self.metadata["feature_stats"]
        self.threshold = float(self.metadata["peak_stress_threshold_mw"])
        self.width_q = self.metadata["uncertainty_width_thresholds_mw"]
        self.train_start = pd.Timestamp(self.metadata["splits"]["train"][0])
        self.train_end = pd.Timestamp(self.metadata["splits"]["train"][1])
        self.test_end = pd.Timestamp(self.metadata["splits"]["test"][1])
        self.regimes = {r["regime"]: r for r in self.report["regime_breakdown"]}

    # ------------------------------------------------------------------ helpers
    @property
    def artifacts_loaded(self) -> bool:
        return len(self.models) == 3 and self.explainer is not None

    def regime_for(self, temp_c: float) -> dict:
        if temp_c < 5:
            name = "Cold tail (<5°C)"
        elif temp_c > 25:
            name = "Hot tail (>25°C)"
        else:
            name = "Mild (5–25°C)"
        r = self.regimes.get(name, {})
        return {
            "regime": name,
            "historical_mae_mw": r.get("mae_mw"),
            "historical_coverage_80": r.get("coverage_80"),
        }

    def uncertainty_level(self, width: float, warnings: List[str]) -> str:
        # Unusual temperature drives large load errors, so it forces "High".
        # Unusual wind / humidity / solar only adds a warning (they move load far less).
        temp_ood = any(w.startswith(("Temperature", "Feels-like", "24h temperature")) for w in warnings)
        if temp_ood or width > self.width_q["p67"]:
            return "High"
        if width > self.width_q["p33"]:
            return "Moderate"
        return "Low"

    def peak_stress_level(self, pct: float) -> str:
        if pct >= 100:
            return "Critical"
        if pct >= 90:
            return "Elevated"
        if pct >= 75:
            return "Normal"
        return "Low"

    def ood_warnings(self, row: pd.Series) -> List[str]:
        out = []
        for col, (name, unit) in OOD_NAMES.items():
            s = self.stats[col]
            v = float(row[col])
            if v < s["min"] or v > s["max"]:
                side = "below the lowest" if v < s["min"] else "above the highest"
                ref = s["min"] if v < s["min"] else s["max"]
                out.append(
                    f"{name} {v:.1f} {unit} is {side} value seen in training ({ref:.1f} {unit}); "
                    "the forecast is a pure extrapolation."
                )
            elif v < s["p01"] or v > s["p99"]:
                side = "below the 1st" if v < s["p01"] else "above the 99th"
                ref = s["p01"] if v < s["p01"] else s["p99"]
                out.append(
                    f"{name} {v:.1f} {unit} is {side} percentile of training data ({ref:.1f} {unit}); "
                    "few comparable hours were seen."
                )
        return out

    def vintage_notes(self, timestamps: Iterable[pd.Timestamp]) -> List[str]:
        ts_max = max(timestamps)
        if ts_max > self.test_end + pd.Timedelta(days=365):
            return [
                f"The model was trained on {self.train_start.year}–{self.test_end.year} load. Forecasts for "
                f"{ts_max.year} assume the same weather-to-load relationship and do not capture later "
                "load growth (e.g. data centres, electrification) or efficiency changes."
            ]
        return []

    # --------------------------------------------------------------- features
    @staticmethod
    def _frame(records: List[dict]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        df = df.rename(
            columns={
                "temperature_c": "temp_c",
                "relative_humidity": "humidity",
                "shortwave_radiation_wm2": "solar_wm2",
                "apparent_temperature_c": "apparent_temp_c",
            }
        )
        df["apparent_temp_c"] = df["apparent_temp_c"].fillna(df["temp_c"]) if "apparent_temp_c" in df else df["temp_c"]
        return df

    def features_single(self, rec: dict) -> pd.DataFrame:
        df = self._frame([rec])
        t = float(df.loc[0, "temp_c"])
        roll = rec.get("temp_rolling_24h_mean_c")
        delta = rec.get("temp_change_24h_c")
        df["temp_roll24_mean"] = t if roll is None else float(roll)
        df["temp_delta24"] = 0.0 if delta is None else float(delta)
        add_weather_features(df)
        add_calendar_features(df)
        return df

    def features_series(self, records: List[dict]) -> pd.DataFrame:
        df = self._frame(records).sort_values("timestamp").reset_index(drop=True)
        t = df["temp_c"].astype(float)
        df["temp_roll24_mean"] = t.rolling(24, min_periods=1).mean()
        df["temp_delta24"] = (t - t.shift(24)).fillna(t - t.iloc[0])
        add_weather_features(df)
        add_calendar_features(df)
        return df

    # --------------------------------------------------------------- inference
    def quantiles(self, df: pd.DataFrame) -> np.ndarray:
        X = df[FEATURES].astype("float32")
        p10 = self.models["p10"].predict(X) - self.cqr_offset
        p50 = self.models["p50"].predict(X)
        p90 = self.models["p90"].predict(X) + self.cqr_offset
        return np.sort(np.vstack([p10, p50, p90]).astype(float), axis=0)

    def explain(self, df: pd.DataFrame, top_k: int = 8) -> List[dict]:
        X = df[FEATURES].astype("float32")
        sv = self.explainer(X)
        base = float(np.atleast_1d(sv.base_values)[0])
        out = []
        for i in range(len(df)):
            vals = dict(zip(FEATURES, sv.values[i].astype(float)))
            row = df.iloc[i]
            contribs = []
            for key, (cols, label) in SHAP_GROUPS.items():
                contribs.append(
                    {
                        "feature": key,
                        "label": label,
                        "input_value": self._display_value(key, row),
                        "contribution_mw": float(sum(vals[c] for c in cols)),
                    }
                )
            contribs.sort(key=lambda c: abs(c["contribution_mw"]), reverse=True)
            top, rest = contribs[:top_k], contribs[top_k:]
            if rest:
                top.append(
                    {
                        "feature": "other",
                        "label": f"{len(rest)} other features",
                        "input_value": None,
                        "contribution_mw": float(sum(c["contribution_mw"] for c in rest)),
                    }
                )
            for c in top:
                c["contribution_mw"] = round(c["contribution_mw"], 1)
            out.append(
                {
                    "base_value_mw": round(base, 1),
                    "prediction_mw": round(base + float(sv.values[i].sum()), 1),
                    "contributions": top,
                }
            )
        return out

    @staticmethod
    def _display_value(key: str, row: pd.Series) -> Optional[str]:
        ts = row["timestamp"]
        if key == "temperature":
            return f"{row['temp_c']:.1f}°C / {c_to_f(row['temp_c']):.0f}°F"
        if key == "apparent_temp_c":
            return f"{row['apparent_temp_c']:.1f}°C"
        if key == "temp_roll24_mean":
            return f"{row['temp_roll24_mean']:.1f}°C"
        if key == "temp_delta24":
            return f"{row['temp_delta24']:+.1f}°C"
        if key == "humidity":
            return f"{row['humidity']:.0f}%"
        if key == "wind_speed_kmh":
            return f"{row['wind_speed_kmh']:.0f} km/h"
        if key == "solar_wm2":
            return f"{row['solar_wm2']:.0f} W/m²"
        if key == "hour":
            return f"{ts.hour:02d}:00"
        if key == "dow":
            return ts.strftime("%A")
        if key == "month":
            return ts.strftime("%B")
        if key == "is_weekend":
            return "Yes" if row["is_weekend"] else "No"
        if key == "is_holiday":
            return "Yes" if row["is_holiday"] else "No"
        return None

    # ---------------------------------------------------------------- public
    def predict_one(self, rec: dict) -> dict:
        df = self.features_single(rec)
        q = self.quantiles(df)[:, 0]
        row = df.iloc[0]
        warnings = self.ood_warnings(row)
        width = float(q[2] - q[0])
        pct = float(q[1] / self.threshold * 100)
        expl = self.explain(df)[0]
        return {
            "timestamp": row["timestamp"].to_pydatetime(),
            "p10_mw": round(float(q[0]), 1),
            "p50_mw": round(float(q[1]), 1),
            "p90_mw": round(float(q[2]), 1),
            "interval_width_mw": round(width, 1),
            "uncertainty_level": self.uncertainty_level(width, warnings),
            "ood_warnings": warnings,
            "peak_stress_risk": round(pct, 1),
            "peak_stress_level": self.peak_stress_level(pct),
            "peak_stress_threshold_mw": round(self.threshold, 1),
            "regime": self.regime_for(float(row["temp_c"])),
            "base_value_mw": expl["base_value_mw"],
            "shap_contributions": expl["contributions"],
            "notes": self.vintage_notes([row["timestamp"]]),
        }

    def predict_batch(self, records: List[dict], context_hours: int = 0, include_hourly_shap: bool = False) -> dict:
        df_all = self.features_series(records)
        df = df_all.iloc[context_hours:].reset_index(drop=True)
        q = self.quantiles(df)
        widths = q[2] - q[0]
        peak_i = int(np.argmax(q[1]))
        expls = self.explain(df) if include_hourly_shap else None
        peak_expl = expls[peak_i] if expls else self.explain(df.iloc[[peak_i]])[0]

        forecasts, all_warn = [], []
        for i in range(len(df)):
            row = df.iloc[i]
            w = self.ood_warnings(row)
            all_warn.extend(w)
            pct = float(q[1, i] / self.threshold * 100)
            forecasts.append(
                {
                    "timestamp": row["timestamp"].to_pydatetime(),
                    "p10_mw": round(float(q[0, i]), 1),
                    "p50_mw": round(float(q[1, i]), 1),
                    "p90_mw": round(float(q[2, i]), 1),
                    "interval_width_mw": round(float(widths[i]), 1),
                    "uncertainty_level": self.uncertainty_level(float(widths[i]), w),
                    "peak_stress_risk": round(pct, 1),
                    "ood_warnings": w,
                    "temperature_c": round(float(row["temp_c"]), 2),
                    "regime": self.regime_for(float(row["temp_c"])),
                    "shap": expls[i] if expls else None,
                }
            )
        pk = forecasts[peak_i]
        peak = {
            "timestamp": pk["timestamp"],
            "p10_mw": pk["p10_mw"],
            "p50_mw": pk["p50_mw"],
            "p90_mw": pk["p90_mw"],
            "interval_width_mw": pk["interval_width_mw"],
            "uncertainty_level": pk["uncertainty_level"],
            "peak_stress_risk": pk["peak_stress_risk"],
            "peak_stress_level": self.peak_stress_level(pk["peak_stress_risk"]),
            "hours_above_stress_threshold_p50": int((q[1] >= self.threshold).sum()),
            "hours_above_stress_threshold_p90": int((q[2] >= self.threshold).sum()),
            "regime": pk["regime"],
        }
        # De-duplicate warnings by their leading feature name, keeping the most extreme message.
        seen, dedup = set(), []
        for w in all_warn:
            key = w.split(" ")[0] + w.split(" ")[1]
            if key not in seen:
                seen.add(key)
                dedup.append(w)
        return {
            "forecasts": forecasts,
            "peak": peak,
            "peak_shap": peak_expl,
            "peak_stress_threshold_mw": round(self.threshold, 1),
            "ood_warnings": dedup,
            "notes": self.vintage_notes(df["timestamp"]),
        }

    def model_info(self) -> dict:
        md, rp = self.metadata, self.report
        return {
            "model_version": md["model_version"],
            "region": md["region"],
            "load_series": md["load_series"],
            "weather_source": md["weather_source"],
            "load_center": md["load_center"],
            "weather_points": md["weather_points"],
            "timezone": md["timezone"],
            "trained_at_utc": md["trained_at_utc"],
            "training_date_range": md["splits"]["train"][:2],
            "calibration_date_range": md["splits"]["calibration"][:2],
            "test_date_range": md["splits"]["test"][:2],
            "split_sizes": {k: v[2] for k, v in md["splits"].items()},
            "features": [{"name": f, "label": FEATURE_LABELS[f]} for f in md["features"]],
            "nominal_coverage": md["nominal_coverage"],
            "cqr_offset_mw": md["cqr_offset_mw"],
            "peak_stress_threshold_mw": md["peak_stress_threshold_mw"],
            "uncertainty_width_thresholds_mw": md["uncertainty_width_thresholds_mw"],
            "test_metrics": rp["test_metrics"],
            "baseline_hour_of_week_mae_mw": rp["baseline_hour_of_week_mae_mw"],
            "calibration": rp["calibration"],
            "regime_breakdown": rp["regime_breakdown"],
            "worst_misses": rp["worst_misses"],
            "feature_stats": md["feature_stats"],
        }
