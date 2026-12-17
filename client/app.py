"""GridPulse — Streamlit executive dashboard.

Run:  API_URL=http://localhost:8000 streamlit run client/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

import api_client as api  # noqa: E402
import charts  # noqa: E402

st.set_page_config(page_title="GridPulse · Load & Peak-Stress Forecaster", page_icon="⚡", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.6rem; max-width: 1400px;}
      .kpi {background:#0f1b2d; color:#fff; border-radius:12px; padding:16px 18px; height:100%;}
      .kpi .lbl {font-size:0.78rem; letter-spacing:.06em; text-transform:uppercase; color:#a9b7cc;}
      .kpi .val {font-size:1.7rem; font-weight:700; margin-top:4px; line-height:1.15;}
      .kpi .sub {font-size:0.85rem; color:#c9d4e3; margin-top:4px;}
      .pill {display:inline-block; padding:2px 10px; border-radius:999px; font-weight:600; font-size:0.95rem;}
      .Low {background:#d8f1e1; color:#14532d;} .Moderate {background:#fdf0c7; color:#7a4a00;}
      .High {background:#fbd5d0; color:#7f1d1d;}
      .callout {border-left:6px solid #1d4e89; background:#eef3fa; padding:14px 18px; border-radius:6px;
                color:#1b2533; margin:6px 0 10px 0;}
      .callout.warn {border-left-color:#c0392b; background:#fdf0ee;}
      .callout p {margin:0 0 6px 0;}
      .src {color:#5b6676; font-size:0.85rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- helpers
def kpi(col, label: str, value: str, sub: str = "") -> None:
    col.markdown(f'<div class="kpi"><div class="lbl">{label}</div><div class="val">{value}</div>'
                 f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def fmt_temp(c: float, unit: str) -> str:
    return f"{c:.1f}°C" if unit == "°C" else f"{c * 9 / 5 + 32:.0f}°F"


@st.cache_data(ttl=600, show_spinner=False)
def cached_model_info() -> dict:
    return api.model_info()


@st.cache_data(ttl=900, show_spinner=False)
def cached_live(points_key: tuple) -> tuple:
    points = [dict(zip(("name", "latitude", "longitude", "weight"), p)) for p in points_key]
    return api.fetch_live_forecast(points)


@st.cache_data(ttl=900, show_spinner=False)
def cached_batch(records_key: tuple, context: int) -> dict:
    return api.predict_batch(list(map(dict, records_key)), context, include_hourly_shap=True)


def freeze(records: list[dict]) -> tuple:
    return tuple(tuple(sorted(r.items())) for r in records)


# --------------------------------------------------------------------------- header
st.markdown("## ⚡ GridPulse")
st.markdown("**Weather-driven electricity load & peak-stress forecaster** · PJM East (Mid-Atlantic U.S.)")

with st.sidebar:
    st.markdown("### Settings")
    unit = st.radio("Temperature unit", ["°C", "°F"], horizontal=True)
    st.markdown(f'<div class="src">API: <code>{api.API_URL}</code></div>', unsafe_allow_html=True)

try:
    info = cached_model_info()
except api.ApiError as e:
    st.error(f"{e}\n\nStart it with `uvicorn server.main:app --port 8000` or set the `API_URL` environment variable.")
    st.stop()

with st.sidebar:
    m = info["test_metrics"]
    st.markdown("### Model card")
    st.markdown(
        f"- Version **{info['model_version']}**\n"
        f"- Trained on {info['training_date_range'][0][:10]} → {info['training_date_range'][1][:10]}\n"
        f"- Test MAPE **{m['mape_pct']:.1f}%**, 80% coverage **{m['coverage_80']*100:.1f}%**\n"
        f"- Peak-stress threshold **{info['peak_stress_threshold_mw']:,.0f} MW**"
    )
    st.markdown('<div class="src">Load: PJM PJME hourly MW. Weather: Open-Meteo (ERA5 archive, live forecast).</div>',
                unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["Live 48-Hour Market Forecast", "Weather Shock Simulator", "Model Performance & Where It Fails"])

# =========================================================================== TAB 1
with tab1:
    points_key = tuple((p["name"], p["latitude"], p["longitude"], p["weight"]) for p in info["weather_points"])
    actuals = None
    live = True
    try:
        records, ctx, start = cached_live(points_key)
        source = (f"Live Open-Meteo forecast issued for {start:%a %d %b %Y, %H:%M} ET · "
                  "weighted across Philadelphia, Newark, Baltimore, Washington DC")
    except Exception:
        live = False
        records, ctx, actuals = api.fallback_window()
        source = ("Open-Meteo is unreachable — showing the latest 48 h of the held-out test set "
                  f"({actuals.timestamp.min():%d %b %Y} → {actuals.timestamp.max():%d %b %Y}) with actual load overlaid")

    try:
        res = cached_batch(freeze(records), ctx)
    except api.ApiError as e:
        st.error(str(e))
        st.stop()

    pk = res["peak"]
    thr = res["peak_stress_threshold_mw"]
    pk_ts = pd.Timestamp(pk["timestamp"])
    half = pk["interval_width_mw"] / 2

    st.markdown(f'<div class="src">{"🟢" if live else "🟠"} {source}</div>', unsafe_allow_html=True)
    st.write("")
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "Peak forecast load", f"{pk['p50_mw']:,.0f} MW",
        f"{pk['peak_stress_risk']:.0f}% of stress threshold · {pk['peak_stress_level']}")
    kpi(c2, "Peak hour", f"{pk_ts:%a %H:%M}", f"{pk_ts:%d %b %Y} (ET)")
    kpi(c3, "80% uncertainty band", f"± {half:,.0f} MW", f"P10 {pk['p10_mw']:,.0f} · P90 {pk['p90_mw']:,.0f}")
    kpi(c4, "Confidence status", f'<span class="pill {pk["uncertainty_level"]}">{pk["uncertainty_level"]} uncertainty</span>',
        f"{pk['regime']['regime']}")

    st.plotly_chart(charts.fan_chart(res["forecasts"], thr, actuals, highlight=pk["timestamp"]),
                    width="stretch")

    # ---- Honest uncertainty callout
    reg = pk["regime"]
    cov = reg.get("historical_coverage_80")
    lines = [
        f"<p><b>How sure are we?</b> At the peak hour the model expects about <b>{pk['p50_mw']:,.0f} MW</b>. "
        f"In 8 out of 10 comparable hours the actual load should land between <b>{pk['p10_mw']:,.0f}</b> and "
        f"<b>{pk['p90_mw']:,.0f} MW</b>.</p>"
    ]
    if cov is not None:
        verdict = ("which matches the 80% target" if cov >= 0.77 else
                   "<b>below the 80% target — treat the band as optimistic</b>")
        lines.append(
            f"<p>In the <b>{reg['regime']}</b> regime the band held the actual load "
            f"<b>{cov*100:.0f}%</b> of the time on unseen test data ({verdict}); typical miss "
            f"{reg['historical_mae_mw']:,.0f} MW.</p>"
        )
    n50, n90 = pk["hours_above_stress_threshold_p50"], pk["hours_above_stress_threshold_p90"]
    if n90:
        lines.append(f"<p><b>Peak stress:</b> {n50} hour(s) exceed the {thr:,.0f} MW threshold at P50, "
                     f"{n90} hour(s) at P90 (plausible upside case).</p>")
    else:
        lines.append(f"<p><b>Peak stress:</b> no hour reaches the {thr:,.0f} MW threshold, even at P90.</p>")
    warn = res["ood_warnings"]
    for w in warn:
        lines.append(f"<p>⚠️ {w}</p>")
    for n in res["notes"]:
        lines.append(f"<p>ℹ️ {n}</p>")
    klass = "callout warn" if (warn or (cov is not None and cov < 0.77)) else "callout"
    st.markdown(f'<div class="{klass}">{"".join(lines)}</div>', unsafe_allow_html=True)

    # ---- SHAP for peak or selected hour
    st.markdown("#### What is driving demand?")
    hours = [pd.Timestamp(f["timestamp"]) for f in res["forecasts"]]
    labels = [f"{h:%a %d %b %H:%M}" + ("  · peak" if h == pk_ts else "") for h in hours]
    sel = st.selectbox("Explain hour", range(len(hours)), index=hours.index(pk_ts), format_func=lambda i: labels[i])
    f = res["forecasts"][sel]
    expl = f["shap"] or res["peak_shap"]
    cc1, cc2 = st.columns([3, 2])
    cc1.plotly_chart(charts.shap_bar(expl, f"Drivers of the {labels[sel].replace('  · peak', '')} forecast"),
                     width="stretch")
    up = [c for c in expl["contributions"] if c["contribution_mw"] > 0 and c["feature"] != "other"]
    down = [c for c in expl["contributions"] if c["contribution_mw"] < 0 and c["feature"] != "other"]
    with cc2:
        st.markdown(f"**Forecast:** {f['p50_mw']:,.0f} MW (P10 {f['p10_mw']:,.0f} – P90 {f['p90_mw']:,.0f})")
        st.markdown(f"**Temperature:** {fmt_temp(f['temperature_c'], unit)} · {f['regime']['regime']}")
        if up:
            st.markdown("**Pushing demand up:** " + ", ".join(
                f"{c['label'].lower()} ({c['contribution_mw']:+,.0f} MW)" for c in up[:3]))
        if down:
            st.markdown("**Holding demand down:** " + ", ".join(
                f"{c['label'].lower()} ({c['contribution_mw']:+,.0f} MW)" for c in down[:3]))
        st.caption("Bars show how far each factor moves this hour's P50 away from the average hour in the "
                   "training data (SHAP values from the P50 model, in MW). Red raises demand, blue lowers it.")

# =========================================================================== TAB 2
with tab2:
    st.markdown("Pick a real historical hour as the baseline, then shock the weather to see how demand and its "
                "drivers respond. Every change calls the live `/predict` endpoint.")
    presets = {
        "Summer heatwave afternoon · 2018-07-01 17:00": "2018-07-01 17:00",
        "Winter cold-snap morning · 2018-01-07 08:00": "2018-01-07 08:00",
        "Mild spring weekday · 2018-04-24 12:00": "2018-04-24 12:00",
        "Shoulder-season evening · 2017-10-10 19:00": "2017-10-10 19:00",
        "Custom date & hour": None,
    }
    l, r = st.columns([1, 2])
    with l:
        choice = st.selectbox("Baseline scenario", list(presets))
        if presets[choice] is None:
            d = st.date_input("Date", pd.Timestamp("2018-06-15"), min_value=pd.Timestamp("2014-01-02"),
                              max_value=pd.Timestamp("2018-08-02"))
            h = st.slider("Hour (ET)", 0, 23, 17)
            ts = pd.Timestamp(d) + pd.Timedelta(hours=h)
        else:
            ts = pd.Timestamp(presets[choice])
        base_rec, truth = api.history_hour(ts)

        st.markdown("**Weather shock**")
        if unit == "°C":
            dt = st.slider("Temperature offset (°C)", -15.0, 15.0, 0.0, 0.5)
        else:
            dt = st.slider("Temperature offset (°F)", -27.0, 27.0, 0.0, 1.0) * 5 / 9
        dh = st.slider("Humidity offset (pct-points)", -40, 40, 0, 5)
        dw = st.slider("Wind speed offset (km/h)", -20, 40, 0, 2)
        ds = st.slider("Solar radiation offset (W/m²)", -600, 600, 0, 25)
        persist = st.toggle("Shock persists for 24 h (heatwave / cold snap)", value=True,
                            help="On: the past 24 hours shift too (rolling mean moves, 24h change unchanged). "
                                 "Off: a sudden front — only this hour shifts, so the 24h change jumps.")

    shocked = dict(base_rec)
    shocked["temperature_c"] = float(max(-45, min(50, base_rec["temperature_c"] + dt)))
    shocked["apparent_temperature_c"] = float(base_rec["apparent_temperature_c"] + dt)
    shocked["relative_humidity"] = float(max(0, min(100, base_rec["relative_humidity"] + dh)))
    shocked["wind_speed_kmh"] = float(max(0, base_rec["wind_speed_kmh"] + dw))
    shocked["shortwave_radiation_wm2"] = float(max(0, min(1400, base_rec["shortwave_radiation_wm2"] + ds)))
    if persist:
        shocked["temp_rolling_24h_mean_c"] = base_rec["temp_rolling_24h_mean_c"] + dt
    else:
        shocked["temp_rolling_24h_mean_c"] = base_rec["temp_rolling_24h_mean_c"] + dt / 24
        shocked["temp_change_24h_c"] = float(max(-40, min(40, base_rec["temp_change_24h_c"] + dt)))

    try:
        b = api.predict(base_rec)
        s = api.predict(shocked)
    except api.ApiError as e:
        st.error(str(e))
        st.stop()

    with r:
        k1, k2, k3 = st.columns(3)
        delta = s["p50_mw"] - b["p50_mw"]
        kpi(k1, "Baseline P50", f"{b['p50_mw']:,.0f} MW",
            f"Actual that hour: {truth['actual_mw']:,.0f} MW · {fmt_temp(base_rec['temperature_c'], unit)}")
        kpi(k2, "Shocked P50", f"{s['p50_mw']:,.0f} MW",
            f"{delta:+,.0f} MW ({delta / b['p50_mw'] * 100:+.1f}%) · {fmt_temp(shocked['temperature_c'], unit)}")
        kpi(k3, "Shocked peak stress", f"{s['peak_stress_risk']:.0f}%",
            f'{s["peak_stress_level"]} · <span class="pill {s["uncertainty_level"]}">{s["uncertainty_level"]}</span>')
        st.plotly_chart(charts.scenario_compare(b, s), width="stretch")
        msgs = []
        if s["regime"]["regime"] != b["regime"]["regime"]:
            msgs.append(f"The shock moves this hour from the <b>{b['regime']['regime']}</b> into the "
                        f"<b>{s['regime']['regime']}</b> regime, where historical band coverage was "
                        f"{(s['regime']['historical_coverage_80'] or 0)*100:.0f}%.")
        msgs += [f"⚠️ {w}" for w in s["ood_warnings"]]
        if msgs:
            st.markdown('<div class="callout warn">' + "".join(f"<p>{x}</p>" for x in msgs) + "</div>",
                        unsafe_allow_html=True)
    st.plotly_chart(charts.shap_compare(b["shap_contributions"], s["shap_contributions"]), width="stretch")

# =========================================================================== TAB 3
with tab3:
    m = info["test_metrics"]
    st.markdown(f"Evaluated on **{m['n_hours']:,} unseen hours** "
                f"({info['test_date_range'][0][:10]} → {info['test_date_range'][1][:10]}), the most recent 15% of the "
                "data. The model never saw these hours during training or calibration.")
    c1, c2, c3, c4 = st.columns(4)
    kpi(c1, "MAE", f"{m['mae_mw']:,.0f} MW", f"RMSE {m['rmse_mw']:,.0f} MW")
    kpi(c2, "MAPE", f"{m['mape_pct']:.2f}%",
        f"vs. {info['baseline_hour_of_week_mae_mw']:,.0f} MW MAE for an hour-of-week average")
    kpi(c3, "80% band coverage", f"{m['coverage_80']*100:.1f}%",
        f"{m['coverage_80_before_cqr']*100:.1f}% before CQR calibration")
    kpi(c4, "Mean pinball loss", f"{m['pinball_loss_mean_mw']:,.0f} MW",
        f"Avg band width {m['mean_interval_width_mw']:,.0f} MW")

    st.markdown("#### Calibration & error by temperature regime")
    st.plotly_chart(charts.regime_chart(info["regime_breakdown"], info["nominal_coverage"]), width="stretch")
    worst_reg = min(info["regime_breakdown"], key=lambda x: x["coverage_80"])
    st.markdown(
        f'<div class="callout warn"><p><b>Where it degrades:</b> the <b>{worst_reg["regime"]}</b> regime has the '
        f'largest errors (MAE {worst_reg["mae_mw"]:,.0f} MW) and its 80% band only covered '
        f'<b>{worst_reg["coverage_80"]*100:.0f}%</b> of test hours. These hours make up just '
        f'{worst_reg["train_share_pct"]:.0f}% of the training data, and the single CQR offset '
        f'({info["cqr_offset_mw"]:+,.0f} MW) is fitted across all regimes, so tail bands are too narrow.</p></div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### Top historical failure cases")
    w = pd.DataFrame(info["worst_misses"])
    w["timestamp"] = pd.to_datetime(w["timestamp"])
    w["temp"] = w["temp_c"].apply(lambda c: fmt_temp(c, unit))
    w["swing"] = w["temp_delta24"].apply(lambda c: f"{c:+.1f}°C" if unit == "°C" else f"{c*9/5:+.0f}°F")
    w["band"] = w.apply(lambda x: f"{x.p10_mw:,.0f} – {x.p90_mw:,.0f}", axis=1)
    view = w[["timestamp", "actual_mw", "p50_mw", "error_mw", "band", "inside_interval", "temp", "swing",
              "humidity", "likely_cause"]]
    st.dataframe(
        view, hide_index=True, width="stretch",
        column_config={
            "timestamp": st.column_config.DatetimeColumn("Hour (ET)", format="ddd D MMM YYYY, HH:mm"),
            "actual_mw": st.column_config.NumberColumn("Actual MW", format="%,.0f"),
            "p50_mw": st.column_config.NumberColumn("P50 MW", format="%,.0f"),
            "error_mw": st.column_config.NumberColumn("Error MW", format="%+,.0f"),
            "band": "P10 – P90 MW",
            "inside_interval": st.column_config.CheckboxColumn("In band?"),
            "temp": "Temp",
            "swing": "24h swing",
            "humidity": st.column_config.NumberColumn("RH %", format="%.0f"),
            "likely_cause": st.column_config.TextColumn("Likely cause", width="large"),
        },
    )
    n_out = int((~w.inside_interval).sum())
    st.markdown(
        f"**Takeaways.** {n_out} of these 10 misses fell outside the 80% band. The recurring failure modes are "
        "(1) **holidays and holiday-adjacent days** (Christmas week, New Year's Day, Black Friday), where behaviour "
        "changes but the holiday flag is sparse or absent; (2) **hot-tail and unseasonable heat**, where air-"
        "conditioning demand depends on multi-day heat build-up and seasonal switch-over not fully captured by a "
        "24-hour rolling mean; and (3) **extreme cold beyond the training range** (e.g. the January 2018 "
        "\"bomb cyclone\" cold snap), where the model must extrapolate heating load."
    )
    with st.expander("Data & methodology"):
        st.markdown(
            f"- **Load:** {info['load_series']}.\n"
            f"- **Weather:** {info['weather_source']}.\n"
            f"- **Split (chronological):** train {info['training_date_range'][0][:10]} → {info['training_date_range'][1][:10]} "
            f"({info['split_sizes']['train']:,} h), calibration {info['calibration_date_range'][0][:10]} → "
            f"{info['calibration_date_range'][1][:10]} ({info['split_sizes']['calibration']:,} h), test "
            f"{info['test_date_range'][0][:10]} → {info['test_date_range'][1][:10]} ({info['split_sizes']['test']:,} h).\n"
            "- **Model:** three XGBoost quantile regressors (P10/P50/P90) on weather + calendar features only "
            "(no lagged load), with Conformalized Quantile Regression on the calibration split.\n"
            "- **Uncertainty levels:** Low / Moderate / High by band width relative to the test-set distribution; "
            "an out-of-range temperature input forces High; other unusual inputs add a warning."
        )
