"""Plotly figure builders.

Kept free of Streamlit so every figure can be constructed and asserted on in a
test without starting a server, which is what ``tests/test_app.py`` does.

Gauge ranges are display ranges, not the physical plausibility limits in
``src.features.quality``. Those limits are deliberately generous (ROP up to
500 m/h) so they catch the impossible without second-guessing the driller; a
gauge scaled to 500 would leave the needle pinned near zero for the whole
replay. These are scaled to what F-9A actually did.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go

TEMPLATE = "plotly_white"

STATUS_COLOURS: dict[str, str] = {
    "green": "#1b5e20",
    "amber": "#e65100",
    "red": "#b71c1c",
}
STATUS_FILL: dict[str, str] = {
    "green": "#e8f5e9",
    "amber": "#fff3e0",
    "red": "#ffebee",
}

ACTUAL_COLOUR = "#111111"
FORECAST_COLOUR = "#6a1b9a"
WATER_COLOUR = "#0d47a1"
OIL_COLOUR = "#1b5e20"

#: Channel -> (label, unit, display max). Display maxima come from the
#: observed F-9A log, not from the physical caps used for masking.
GAUGE_SPECS: dict[str, tuple[str, str, float]] = {
    "hookload": ("Hookload", "kkgf", 150.0),
    "standpipe_pressure": ("Standpipe pressure", "kPa", 30_000.0),
    "surface_torque": ("Surface torque", "kN.m", 30.0),
    "rop": ("ROP", "m/h", 200.0),
    "rpm": ("RPM", "rpm", 250.0),
}


def _clean(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) or math.isinf(number) else number


# --------------------------------------------------------------------------
# Panel 1 - field overview
# --------------------------------------------------------------------------


def health_gauge(well_id: str, index: float, status: str) -> go.Figure:
    """A single well's health as a traffic-lit gauge."""
    value = _clean(index)
    colour = STATUS_COLOURS.get(status, "#616161")
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value if value is not None else 0,
            number={"suffix": "", "font": {"size": 26, "color": colour}},
            title={
                "text": (
                    f"<b>{well_id}</b><br>"
                    f"<span style='font-size:0.8em'>{status.upper()}</span>"
                ),
                "font": {"size": 13},
            },
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1},
                "bar": {"color": colour, "thickness": 0.7},
                "steps": [
                    {"range": [0, 50], "color": STATUS_FILL["red"]},
                    {"range": [50, 75], "color": STATUS_FILL["amber"]},
                    {"range": [75, 100], "color": STATUS_FILL["green"]},
                ],
                "threshold": {
                    "line": {"color": colour, "width": 3},
                    "thickness": 0.8,
                    "value": value if value is not None else 0,
                },
            },
        )
    )
    figure.update_layout(
        template=TEMPLATE, height=210, margin={"l": 20, "r": 20, "t": 60, "b": 10}
    )
    return figure


def field_production_bars(snapshot: pd.DataFrame) -> go.Figure:
    """Oil and water by well for the current simulated day."""
    figure = go.Figure()
    if snapshot.empty:
        figure.update_layout(template=TEMPLATE, height=280)
        return figure

    figure.add_bar(
        x=snapshot["well_id"], y=snapshot.get("oil"), name="oil", marker_color=OIL_COLOUR
    )
    figure.add_bar(
        x=snapshot["well_id"], y=snapshot.get("water"), name="water",
        marker_color=WATER_COLOUR,
    )
    figure.update_layout(
        template=TEMPLATE,
        barmode="group",
        height=280,
        yaxis_title="Sm3/d",
        margin={"l": 40, "r": 20, "t": 30, "b": 40},
        legend={"orientation": "h", "y": 1.12},
    )
    return figure


# --------------------------------------------------------------------------
# Panel 2 - production vs forecast
# --------------------------------------------------------------------------


def _one_model_only(predictions: pd.DataFrame | None) -> None:
    """Reject a frame still holding more than one model's rows."""
    if predictions is None or predictions.empty:
        return
    if "model" not in predictions.columns:
        return
    models = sorted(predictions["model"].dropna().unique())
    if len(models) > 1:
        raise ValueError(
            "predictions hold several models and would be drawn as one "
            f"series: {models}. Narrow to the chosen model first."
        )


def forecast_chart(
    history: pd.DataFrame,
    predictions: pd.DataFrame | None,
    well_id: str,
    *,
    time_column: str = "DATEPRD",
    actual_column: str = "BORE_OIL_VOL",
    model_label: str | None = None,
) -> go.Figure:
    """Actual oil against one model's one-step predictions.

    ``predictions`` must already be narrowed to a single model. The saved
    parquet holds every candidate's rows, five per date, and passing it
    unfiltered drew a single "forecast" line sawtoothing between five models
    on each day while the legend named only one of them. That is checked
    here rather than trusted, because the result looked plausible enough to
    ship.

    ``model_label`` names the model in the legend. Without it the legend
    stays generic rather than asserting a model it cannot verify.
    """
    _one_model_only(predictions)
    figure = go.Figure()
    if not history.empty:
        figure.add_scatter(
            x=history[time_column],
            y=history[actual_column],
            name="actual",
            mode="lines",
            line={"color": ACTUAL_COLOUR, "width": 1.6},
        )
    if predictions is not None and not predictions.empty:
        figure.add_scatter(
            x=predictions[time_column],
            y=predictions["y_pred"],
            name=(
                f"forecast ({model_label}, 1-step)"
                if model_label
                else "forecast (1-step)"
            ),
            mode="lines",
            line={"color": FORECAST_COLOUR, "width": 1.3, "dash": "dot"},
        )
    figure.update_layout(
        template=TEMPLATE,
        height=420,
        title=f"{well_id} - oil rate, actual vs forecast",
        yaxis_title="BORE_OIL_VOL (Sm3/d)",
        xaxis_title="date",
        margin={"l": 50, "r": 20, "t": 50, "b": 40},
        legend={"orientation": "h", "y": 1.08},
        hovermode="x unified",
    )
    return figure


def residual_chart(predictions: pd.DataFrame, *, time_column: str = "DATEPRD") -> go.Figure:
    """Forecast error over time, so bias is visible rather than averaged away.

    Single-model, for the same reason as :func:`forecast_chart`: residuals
    from five models interleaved on one date axis describe nothing.
    """
    _one_model_only(predictions)
    figure = go.Figure()
    if not predictions.empty:
        residual = predictions["y_true"] - predictions["y_pred"]
        figure.add_bar(
            x=predictions[time_column], y=residual, name="actual - forecast",
            marker_color=FORECAST_COLOUR,
        )
        figure.add_hline(y=0, line_width=1, line_color=ACTUAL_COLOUR)
    figure.update_layout(
        template=TEMPLATE,
        height=220,
        yaxis_title="residual (Sm3/d)",
        margin={"l": 50, "r": 20, "t": 20, "b": 40},
        showlegend=False,
    )
    return figure


# --------------------------------------------------------------------------
# Panel 3 - drilling gauges
# --------------------------------------------------------------------------


def drilling_gauges(readings: dict[str, Any]) -> go.Figure:
    """Five channel gauges in one row."""
    channels = list(GAUGE_SPECS)
    figure = go.Figure()
    for position, channel in enumerate(channels):
        label, unit, ceiling = GAUGE_SPECS[channel]
        value = _clean(readings.get(channel))
        figure.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=value if value is not None else 0,
                number={"suffix": f" {unit}", "font": {"size": 17}},
                title={"text": f"<b>{label}</b>", "font": {"size": 12}},
                gauge={
                    "axis": {"range": [0, ceiling], "tickwidth": 1},
                    "bar": {"color": "#0d47a1", "thickness": 0.65},
                    "bgcolor": "#fafafa",
                },
                domain={"row": 0, "column": position},
            )
        )
    figure.update_layout(
        template=TEMPLATE,
        grid={"rows": 1, "columns": len(channels), "pattern": "independent"},
        height=230,
        margin={"l": 10, "r": 10, "t": 50, "b": 10},
    )
    return figure


def drilling_trend(frame: pd.DataFrame, channels: list[str]) -> go.Figure:
    """Recent history of the gauge channels, stacked."""
    from plotly.subplots import make_subplots

    present = [c for c in channels if c in frame.columns]
    if frame.empty or not present:
        figure = go.Figure()
        figure.update_layout(template=TEMPLATE, height=320)
        return figure

    figure = make_subplots(
        rows=len(present), cols=1, shared_xaxes=True, vertical_spacing=0.04
    )
    for index, channel in enumerate(present, start=1):
        label = GAUGE_SPECS.get(channel, (channel, "", 0))[0]
        figure.add_scatter(
            x=frame["timestamp"], y=frame[channel], name=label, mode="lines",
            line={"width": 1.1}, row=index, col=1,
        )
        figure.update_yaxes(title_text=label, row=index, col=1, title_font={"size": 9})
    figure.update_layout(
        template=TEMPLATE,
        height=110 * len(present),
        showlegend=False,
        margin={"l": 60, "r": 20, "t": 20, "b": 30},
    )
    return figure


# --------------------------------------------------------------------------
# Panel 4 - KPI time series
# --------------------------------------------------------------------------


def kpi_series(
    frame: pd.DataFrame,
    column: str,
    *,
    title: str,
    unit: str = "",
    colour: str = "#0d47a1",
    reference: float | None = None,
    reference_label: str = "",
) -> go.Figure:
    """One KPI over replayed time, with an optional reference line."""
    figure = go.Figure()
    if not frame.empty and column in frame.columns:
        figure.add_scatter(
            x=frame["timestamp"], y=frame[column], mode="lines",
            line={"color": colour, "width": 1.6}, name=title,
        )
    if reference is not None:
        figure.add_hline(
            y=reference, line_dash="dash", line_color="#757575",
            annotation_text=reference_label or f"{reference:g}",
            annotation_position="top left",
        )
    figure.update_layout(
        template=TEMPLATE,
        height=260,
        title=title,
        yaxis_title=unit,
        margin={"l": 50, "r": 20, "t": 45, "b": 35},
        showlegend=False,
        hovermode="x unified",
    )
    return figure


def health_series(frame: pd.DataFrame) -> go.Figure:
    """Health index over time, banded green / amber / red."""
    figure = go.Figure()
    if not frame.empty and "health_index" in frame.columns:
        figure.add_scatter(
            x=frame["timestamp"], y=frame["health_index"], mode="lines",
            line={"color": "#111111", "width": 1.8}, name="health index",
        )
    figure.add_hrect(y0=75, y1=100, fillcolor=STATUS_FILL["green"], opacity=0.55, line_width=0)
    figure.add_hrect(y0=50, y1=75, fillcolor=STATUS_FILL["amber"], opacity=0.55, line_width=0)
    figure.add_hrect(y0=0, y1=50, fillcolor=STATUS_FILL["red"], opacity=0.55, line_width=0)
    figure.update_layout(
        template=TEMPLATE,
        height=300,
        title="Health index over replayed time",
        yaxis={"range": [0, 100], "title": "0-100"},
        margin={"l": 50, "r": 20, "t": 45, "b": 35},
        showlegend=False,
        hovermode="x unified",
    )
    return figure
