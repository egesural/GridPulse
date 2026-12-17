# GridPulse ⚡

**Weather-driven electricity load and peak-stress forecaster for PJM East (Mid-Atlantic U.S.)**

## 1. What the app does

GridPulse forecasts hourly electricity demand (MW) for the **PJM East (PJME)** grid region from weather and calendar inputs. It returns a calibrated **P10 / P50 / P90** range rather than a single number, and it reports where it is unreliable.

- **Data (real, no synthetic values):** 40,186 hours of PJM PJME metered load (Jan 2014 to Aug 2018) from the public *Hourly Energy Consumption* dataset. This is joined with hourly ERA5 weather from the **Open-Meteo Archive API**, weighted across Philadelphia, Newark, Baltimore and Washington DC.
- **Model:** three XGBoost quantile regressors (α = 0.10 / 0.50 / 0.90) on weather and calendar features only: temperature, HDD/CDD, feels-like temperature, humidity, wind, solar radiation, 24 h rolling mean temperature, 24 h temperature change, cyclical hour/day/month, weekend and U.S. federal holiday. **Conformalized Quantile Regression (CQR)** on a separate calibration period makes the 80% band hold its nominal coverage.
- **Strict chronological split:** train 2014-01-01 → 2017-03-18 (70%), calibration → 2017-11-24 (15%), test → 2018-08-02 (15%).

**Held-out test results (6,028 unseen hours, Nov 2017 → Aug 2018):**

| Metric | Value |
|---|---|
| MAE / RMSE | **814 MW** / 1,094 MW |
| MAPE | **2.50%** |
| Mean pinball loss (P10/P50/P90) | 264 MW (190 / 407 / 196) |
| Empirical 80% interval coverage | **80.8%** (66.7% before CQR) |
| Hour-of-week average baseline MAE | 3,897 MW |

| Temperature regime | Test hours | MAE | 80% coverage | Share of training hours |
|---|---|---|---|---|
| Cold tail (<5 °C) | 2,140 | 869 MW | 80.2% | 28% |
| Mild (5–25 °C) | 3,265 | 693 MW | 84.5% | 60% |
| Hot tail (>25 °C) | 623 | 1,257 MW | **63.2%** ⚠️ | 12% |

The Streamlit dashboard has three tabs:
1. **Live 48-Hour Market Forecast:** pulls the live Open-Meteo forecast and shows KPI cards, a P10–P90 fan chart against the historical 95th-percentile peak-stress threshold (43,315 MW), a plain-English uncertainty callout with OOD warnings, and a SHAP driver chart for the peak hour or any hour you select. If Open-Meteo is unreachable, it falls back to the last 48 h of the test set and overlays actual load.
2. **Weather Shock Simulator:** start from a real historical hour, then shock temperature, humidity, wind or solar. The tab compares baseline and shocked P10/P50/P90 and shows how the SHAP drivers move.
3. **Model Performance & Where It Fails:** shows MAE and coverage by temperature regime, plus the 10 worst test-set misses with a likely cause for each.

| Live 48-hour forecast | What drives demand (SHAP) |
|---|---|
| ![Live forecast](docs/screenshots/1_live_forecast.jpg) | ![SHAP drivers](docs/screenshots/2_live_drivers.jpg) |
| **Weather shock simulator** | **Where the model fails** |
| ![Shock simulator](docs/screenshots/3_shock_simulator.jpg) | ![Model performance](docs/screenshots/4_model_performance.jpg) |

## 2. Where it runs

| Service | Local URL | Hosted URL (fill in after deploying) |
|---|---|---|
| FastAPI server | http://localhost:8000 (docs at `/docs`) | `https://<your-service>.onrender.com` |
| Streamlit client | http://localhost:8501 | `https://<your-app>.streamlit.app` |

**Deploy the API on Render:** create a *Web Service* from this repo, or use the included `render.yaml` blueprint.
- Build command: `pip install -r server/requirements.txt`
- Start command: `uvicorn server.main:app --host 0.0.0.0 --port $PORT`
- Environment: `PYTHON_VERSION=3.12.8`

Render provides `PORT`. Model artifacts load from the repo at startup, so the service does not retrain.

**Deploy the client on Streamlit Community Cloud:** create a new app from this repo with main file `client/app.py`. Streamlit Cloud installs `client/requirements.txt` automatically. Under *Settings → Secrets*, add:
```toml
API_URL = "https://<your-service>.onrender.com"
```
Note that Render free instances sleep when idle, so the first request can take about 30–60 s.

## 3. What is in the repository

```
gridpulse/
├── data/
│   ├── fetch_and_prepare_data.py      # downloads PJME load + Open-Meteo archive weather, merges → parquet
│   └── processed_load_weather.parquet # cleaned hourly dataset (0.9 MB, committed)
├── model/
│   ├── features.py                    # shared feature engineering (training + serving)
│   ├── train.py                       # chronological split, XGBoost quantile models, CQR, evaluation
│   ├── model_p10.joblib  model_p50.joblib  model_p90.joblib
│   ├── metadata.json                  # features, splits, CQR offset, OOD stats, thresholds
│   └── evaluation_report.json         # test metrics, regime breakdown, top-10 worst misses
├── server/
│   ├── main.py                        # FastAPI app: /health /model-info /predict /predict-batch
│   ├── schemas.py                     # Pydantic request/response models
│   ├── predictor.py                   # inference, CQR intervals, OOD flags, SHAP (TreeExplainer)
│   └── requirements.txt
├── client/
│   ├── app.py                         # Streamlit dashboard (3 tabs)
│   ├── charts.py                      # Plotly figures
│   ├── api_client.py                  # API calls, live Open-Meteo forecast, offline fallback
│   └── requirements.txt
├── tests/test_api.py                  # pytest smoke tests for all endpoints
├── docs/screenshots/                  # dashboard screenshots used in this README
├── .streamlit/config.toml             # light, high-contrast theme
├── render.yaml                        # Render blueprint for the API
├── requirements-dev.txt               # server + client + pytest (for running everything in one env)
└── README.md
```

## 4. How to run it locally

You need Python 3.10 or newer (a fresh clone was tested on 3.12 and 3.14). Run all commands from the repo root.

```bash
git clone https://github.com/egesural/GridPulse.git && cd GridPulse
```

**Terminal 1: API server**
```bash
python3 -m venv .venv-server && source .venv-server/bin/activate
pip install -r server/requirements.txt
uvicorn server.main:app --port 8000          # or: PORT=8000 python server/main.py
```

**Terminal 2: Streamlit client**
```bash
python3 -m venv .venv-client && source .venv-client/bin/activate
pip install -r client/requirements.txt
API_URL=http://localhost:8000 streamlit run client/app.py
```

**Tests** (in a separate environment):
```bash
python3 -m venv .venv-dev && source .venv-dev/bin/activate
pip install -r requirements-dev.txt
pytest -q
```

**Optional: rebuild data and retrain from scratch** (needs internet; takes about 1 minute):
```bash
python data/fetch_and_prepare_data.py
python model/train.py
```
If the load download fails, put `PJME_hourly.csv` (columns `Datetime,PJME_MW`) in `data/raw/` and run the script again.

## 5. Its limits

- **Weather and calendar features only.** The model never sees lagged load, generator outages, transmission constraints, prices, fuel costs, demand response or economic activity. It predicts what weather usually implies; it is not an operational short-term forecast. PJM's own forecasts, which use recent load, are far more accurate at short horizons.
- **Tail under-coverage.** CQR applies one offset across all conditions, so coverage is about 80% overall but only **63% above 25 °C**. Hot hours are 12% of training data, and AC demand depends on multi-day heat build-up. Extreme cold beyond the training range (the January 2018 cold snap) is also extrapolated. The app shows these warnings rather than hiding them.
- **Holidays.** Federal holidays are flagged, but bridge days, Christmas week and Black Friday are not. Several of the worst misses fall on these days.
- **Data vintage.** The public PJME series ends in August 2018. Live 2026 forecasts assume the 2014–2018 weather-to-load relationship and miss later structural changes such as data-centre growth, electrification and efficiency gains. The API returns a note saying so.
- **Single region, single weather proxy.** The model covers PJM East only. Weather is a fixed-weight average of four cities, which is an approximation of the true load-weighted weather.
- **SHAP explains the model, not physics.** Correlated inputs (temperature, feels-like temperature, rolling mean) share credit somewhat arbitrarily.

## 6. AI use

I used an AI coding assistant to help write, test and debug much of the code, working from a specification I wrote for the data, model, API and dashboard. I directed the project, checked the reported results against the real data, and prepared the presentation and video myself.
