"""Pydantic request/response models for the GridPulse API."""
from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel, Field, model_validator


class HourlyWeather(BaseModel):
    """Weather for one hour at the PJM East load centre (local US/Eastern time)."""

    timestamp: datetime = Field(..., description="Local wall-clock hour (America/New_York), e.g. 2025-07-21T17:00")
    temperature_c: float = Field(..., ge=-45, le=50, description="2 m air temperature, °C")
    relative_humidity: float = Field(..., ge=0, le=100, description="Relative humidity, %")
    wind_speed_kmh: float = Field(..., ge=0, le=200, description="10 m wind speed, km/h")
    shortwave_radiation_wm2: float = Field(..., ge=0, le=1400, description="Shortwave solar radiation, W/m²")
    apparent_temperature_c: Optional[float] = Field(
        None, ge=-60, le=65, description="Feels-like temperature, °C (defaults to air temperature)"
    )
    temp_rolling_24h_mean_c: Optional[float] = Field(
        None, ge=-45, le=50, description="Single-hour /predict only: mean temperature over the past 24h (defaults to current)"
    )
    temp_change_24h_c: Optional[float] = Field(
        None, ge=-40, le=40, description="Single-hour /predict only: temperature now minus 24h ago (defaults to 0)"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "timestamp": "2025-07-21T17:00:00",
                "temperature_c": 34.0,
                "relative_humidity": 45,
                "wind_speed_kmh": 9,
                "shortwave_radiation_wm2": 620,
                "apparent_temperature_c": 37.5,
            }
        }
    }


class BatchRequest(BaseModel):
    records: List[HourlyWeather] = Field(..., min_length=1, max_length=400)
    context_hours: int = Field(
        0, ge=0, le=168,
        description="Number of leading records used only as weather history for 24h rolling features; not forecast.",
    )
    include_hourly_shap: bool = Field(False, description="Return SHAP drivers for every forecast hour, not just the peak.")

    @model_validator(mode="after")
    def _check(self):
        if self.context_hours >= len(self.records):
            raise ValueError("context_hours must be smaller than the number of records")
        ts = [r.timestamp for r in self.records]
        if any(b <= a for a, b in zip(ts, ts[1:])):
            raise ValueError("records must be sorted by strictly increasing timestamp")
        return self


class ShapContribution(BaseModel):
    feature: str
    label: str
    input_value: Optional[str] = None
    contribution_mw: float


class ShapExplanation(BaseModel):
    base_value_mw: float = Field(..., description="Average P50 model output over the training data")
    prediction_mw: float = Field(..., description="base_value_mw + sum of all contributions (raw P50)")
    contributions: List[ShapContribution]


class RegimeInfo(BaseModel):
    regime: str
    historical_mae_mw: Optional[float] = None
    historical_coverage_80: Optional[float] = None


class HourForecast(BaseModel):
    timestamp: datetime
    p10_mw: float
    p50_mw: float
    p90_mw: float
    interval_width_mw: float
    uncertainty_level: str
    peak_stress_risk: float = Field(..., description="P50 as % of the historical 95th-percentile load")
    ood_warnings: List[str]
    temperature_c: float
    regime: RegimeInfo
    shap: Optional[ShapExplanation] = None


class PredictResponse(BaseModel):
    timestamp: datetime
    p10_mw: float
    p50_mw: float
    p90_mw: float
    interval_width_mw: float
    uncertainty_level: str
    ood_warnings: List[str]
    peak_stress_risk: float = Field(..., description="P50 as % of the historical 95th-percentile load")
    peak_stress_level: str
    peak_stress_threshold_mw: float
    regime: RegimeInfo
    base_value_mw: float
    shap_contributions: List[ShapContribution]
    notes: List[str] = []


class PeakSummary(BaseModel):
    timestamp: datetime
    p10_mw: float
    p50_mw: float
    p90_mw: float
    interval_width_mw: float
    uncertainty_level: str
    peak_stress_risk: float
    peak_stress_level: str
    hours_above_stress_threshold_p50: int
    hours_above_stress_threshold_p90: int
    regime: RegimeInfo


class BatchResponse(BaseModel):
    forecasts: List[HourForecast]
    peak: PeakSummary
    peak_shap: ShapExplanation
    peak_stress_threshold_mw: float
    ood_warnings: List[str] = Field(..., description="De-duplicated warnings across all forecast hours")
    notes: List[str] = []
