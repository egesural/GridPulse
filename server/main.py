"""GridPulse FastAPI server.

Run from the repository root:
    uvicorn server.main:app --port 8000
or
    python server/main.py            # honours the PORT env var (default 8000)
"""
from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from server.predictor import Predictor  # noqa: E402
from server.schemas import (  # noqa: E402
    BatchRequest,
    BatchResponse,
    HourlyWeather,
    PredictResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = Predictor()
    yield
    app.state.predictor = None


app = FastAPI(
    title="GridPulse API",
    description="Weather-driven electricity load & peak-stress forecaster (PJM East) with calibrated P10/P50/P90 intervals.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _predictor(request: Request) -> Predictor:
    p = getattr(request.app.state, "predictor", None)
    if p is None:
        raise HTTPException(status_code=503, detail="Model artifacts not loaded")
    return p


@app.get("/")
def root():
    return {"service": "GridPulse API", "docs": "/docs", "endpoints": ["/health", "/model-info", "/predict", "/predict-batch"]}


@app.get("/health")
def health(request: Request):
    p = getattr(request.app.state, "predictor", None)
    ok = p is not None and p.artifacts_loaded
    return {
        "status": "ok" if ok else "degraded",
        "model_version": p.metadata["model_version"] if p else None,
        "artifacts": {
            "model_p10": bool(p and "p10" in p.models),
            "model_p50": bool(p and "p50" in p.models),
            "model_p90": bool(p and "p90" in p.models),
            "metadata": bool(p and p.metadata),
            "evaluation_report": bool(p and p.report),
            "shap_explainer": bool(p and p.explainer is not None),
        },
    }


@app.get("/model-info")
def model_info(request: Request):
    return _predictor(request).model_info()


@app.post("/predict", response_model=PredictResponse)
def predict(body: HourlyWeather, request: Request):
    return _predictor(request).predict_one(body.model_dump())


@app.post("/predict-batch", response_model=BatchResponse)
def predict_batch(body: BatchRequest, request: Request):
    return _predictor(request).predict_batch(
        [r.model_dump() for r in body.records],
        context_hours=body.context_hours,
        include_hourly_shap=body.include_hourly_shap,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
