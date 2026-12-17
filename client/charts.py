"""Plotly figures for the GridPulse dashboard."""
from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

INK = "#1b2533"
MUTED = "#5b6676"
GRID = "#e3e7ee"
P50 = "#1d4e89"
BAND = "rgba(29, 78, 137, 0.18)"
STRESS = "#c0392b"
ACTUAL = "#111111"
UP = "#c8553d"     # pushes demand up
DOWN = "#2a7f9e"   # pushes demand down
OK = "#2e8b57"
WARN = "#d68a00"

FONT = dict(family="Inter, Segoe UI, Helvetica, Arial, sans-serif", color=INK, size=13)


def _layout(fig: go.Figure, height: int, title: Optional[str] = None) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        font=FONT,
        title=dict(text=title, x=0, xanchor="left", font=dict(size=16)) if title else None,
        margin=dict(l=10, r=10, t=50 if title else 20, b=10),
        hoverlabel=dict(bgcolor="white", font_size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(gridcolor=GRID, linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, linecolor=GRID)
    return fig


def fan_chart(forecasts: list[dict], threshold_mw: float, actuals: Optional[pd.DataFrame] = None,
              highlight: Optional[str] = None) -> go.Figure:
    df = pd.DataFrame(forecasts)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.timestamp, y=df.p90_mw, line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=df.timestamp, y=df.p10_mw, fill="tonexty", fillcolor=BAND, line=dict(width=0),
        name="80% band (P10–P90)", hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=df.timestamp, y=df.p50_mw, name="P50 forecast", line=dict(color=P50, width=3),
        customdata=df[["p10_mw", "p90_mw", "uncertainty_level"]],
        hovertemplate="<b>%{x|%a %d %b %H:%M}</b><br>P50 %{y:,.0f} MW<br>"
                      "P10–P90 %{customdata[0]:,.0f} – %{customdata[1]:,.0f} MW<br>"
                      "Uncertainty: %{customdata[2]}<extra></extra>",
    ))
    if actuals is not None and len(actuals):
        fig.add_trace(go.Scatter(
            x=pd.to_datetime(actuals.timestamp), y=actuals.load_mw, name="Actual load",
            line=dict(color=ACTUAL, width=1.5, dash="dot"),
            hovertemplate="Actual %{y:,.0f} MW<extra></extra>",
        ))
    fig.add_hline(
        y=threshold_mw, line=dict(color=STRESS, width=2, dash="dash"),
        annotation_text=f"Peak-stress threshold (hist. P95) {threshold_mw:,.0f} MW",
        annotation_position="top left", annotation_font_color=STRESS,
    )
    if highlight:
        fig.add_vline(x=pd.Timestamp(highlight), line=dict(color=MUTED, width=1, dash="dot"))
    ymin = min(df.p10_mw.min(), threshold_mw) * 0.95
    ymax = max(df.p90_mw.max(), threshold_mw) * 1.03
    fig.update_yaxes(title="Load (MW)", range=[ymin, ymax], tickformat=",")
    return _layout(fig, 430)


def shap_bar(explanation: dict, title: str) -> go.Figure:
    c = pd.DataFrame(explanation["contributions"])
    c = c.iloc[::-1]  # largest at top
    labels = [f"{l}  ({v})" if isinstance(v, str) and v else l for l, v in zip(c.label, c.input_value)]
    colors = [UP if v >= 0 else DOWN for v in c.contribution_mw]
    fig = go.Figure(go.Bar(
        x=c.contribution_mw, y=labels, orientation="h", marker_color=colors,
        text=[f"{v:+,.0f} MW" for v in c.contribution_mw], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x:+,.0f} MW<extra></extra>",
    ))
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    span = c.contribution_mw.abs().max() or 1
    lo = min(0.0, c.contribution_mw.min()) - span * 0.45
    hi = max(0.0, c.contribution_mw.max()) + span * 0.45
    fig.update_xaxes(title="MW vs. average hour", range=[lo, hi], tickformat="+,")
    subtitle = (f"<br><span style='font-size:12px;color:{MUTED}'>Average-hour baseline "
                f"{explanation['base_value_mw']:,.0f} MW → this hour {explanation['prediction_mw']:,.0f} MW</span>")
    fig = _layout(fig, 90 + 38 * len(c), title + subtitle)
    fig.update_layout(margin=dict(t=70, r=30))
    return fig


def shap_compare(base: list[dict], shocked: list[dict]) -> go.Figure:
    b = {c["label"]: c["contribution_mw"] for c in base}
    s = {c["label"]: c["contribution_mw"] for c in shocked}
    labels = [l for l in b if not l.endswith("other features")]
    labels += [l for l in s if l not in labels and not l.endswith("other features")]
    labels = sorted(labels, key=lambda l: max(abs(b.get(l, 0)), abs(s.get(l, 0))))
    fig = go.Figure()
    fig.add_trace(go.Bar(y=labels, x=[b.get(l, 0) for l in labels], orientation="h", name="Baseline",
                         marker_color="#9aa7b8"))
    fig.add_trace(go.Bar(y=labels, x=[s.get(l, 0) for l in labels], orientation="h", name="Shocked",
                         marker_color=P50))
    fig.add_vline(x=0, line=dict(color=MUTED, width=1))
    fig.update_layout(barmode="group")
    fig.update_xaxes(title="Contribution to P50 (MW)", tickformat="+,")
    return _layout(fig, 80 + 42 * len(labels), "How the demand drivers shift")


def scenario_compare(base: dict, shocked: dict) -> go.Figure:
    fig = go.Figure()
    for name, d, color in (("Baseline", base, "#9aa7b8"), ("Shocked", shocked, P50)):
        fig.add_trace(go.Scatter(
            x=[name], y=[d["p50_mw"]], mode="markers", marker=dict(size=16, color=color),
            error_y=dict(type="data", symmetric=False, array=[d["p90_mw"] - d["p50_mw"]],
                         arrayminus=[d["p50_mw"] - d["p10_mw"]], thickness=3, width=18, color=color),
            name=name, hovertemplate=f"{name}<br>P50 %{{y:,.0f}} MW<br>P10 {d['p10_mw']:,.0f} · "
                                     f"P90 {d['p90_mw']:,.0f}<extra></extra>",
        ))
    thr = base["peak_stress_threshold_mw"]
    fig.add_hline(y=thr, line=dict(color=STRESS, dash="dash", width=2),
                  annotation_text=f"Peak-stress threshold {thr:,.0f} MW", annotation_font_color=STRESS)
    lo = min(base["p10_mw"], shocked["p10_mw"], thr) * 0.95
    hi = max(base["p90_mw"], shocked["p90_mw"], thr) * 1.04
    fig.update_yaxes(title="Load (MW)", range=[lo, hi], tickformat=",")
    fig.update_layout(showlegend=False)
    return _layout(fig, 380, "P10 / P50 / P90 demand")


def regime_chart(regimes: list[dict], nominal: float) -> go.Figure:
    r = pd.DataFrame(regimes)
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.12,
        subplot_titles=("Point error (MAE) by temperature regime", "Empirical 80% interval coverage"),
    )
    fig.add_trace(go.Bar(
        x=r.regime, y=r.mae_mw, marker_color=[P50, "#7d9cc4", P50], showlegend=False,
        text=[f"{v:,.0f} MW<br>MAPE {m:.1f}%" for v, m in zip(r.mae_mw, r.mape_pct)], textposition="outside",
        customdata=r[["n_hours", "train_share_pct"]],
        hovertemplate="%{x}<br>MAE %{y:,.0f} MW<br>%{customdata[0]:,} test hours"
                      "<br>%{customdata[1]}% of training hours<extra></extra>",
    ), row=1, col=1)
    cov = r.coverage_80 * 100
    colors = [OK if c >= (nominal * 100 - 3) else (WARN if c >= 70 else STRESS) for c in cov]
    fig.add_trace(go.Bar(
        x=r.regime, y=cov, marker_color=colors, showlegend=False,
        text=[f"{c:.1f}%" for c in cov], textposition="outside",
        customdata=r[["mean_interval_width_mw"]],
        hovertemplate="%{x}<br>Coverage %{y:.1f}%<br>Mean band width %{customdata[0]:,.0f} MW<extra></extra>",
    ), row=1, col=2)
    fig.add_hline(y=nominal * 100, line=dict(color=INK, dash="dash", width=1.5), row=1, col=2,
                  annotation_text=f"Target {nominal*100:.0f}%", annotation_position="bottom right")
    fig.update_yaxes(title="MAE (MW)", tickformat=",", range=[0, r.mae_mw.max() * 1.3], row=1, col=1)
    fig.update_yaxes(title="Coverage (%)", range=[0, 105], row=1, col=2)
    return _layout(fig, 420)
