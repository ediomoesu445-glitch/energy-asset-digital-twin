"""The four dashboard panels.

Each takes the shared :class:`~app.state.DashboardState` and renders itself.
Panels never advance the replay; ``main`` owns that, so a panel can be
re-rendered without moving the simulated clock.
"""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from app import charts
from app.state import (
    DRILLING_BIN_SECONDS,
    DRILLING_WELL,
    REVIEW_SPEED,
    REVIEW_SPEED_LABEL,
    DashboardState,
    anomaly_paths,
    event_lead_bins,
    forecast_paths,
    load_anomaly_events,
    load_anomaly_scores,
    load_manifest,
    load_production_frame,
    load_saved_predictions,
)
from src.anomaly import COMBINED_ONLY_LABEL

DATE = "DATEPRD"
OIL = "BORE_OIL_VOL"


def _fmt(value, digits: int = 1, dash: str = "--") -> str:
    if value is None:
        return dash
    try:
        number = float(value)
    except (TypeError, ValueError):
        return dash
    return dash if math.isnan(number) else f"{number:,.{digits}f}"


def _well_history(well_id: str) -> pd.DataFrame:
    """One well's history, off the shared cached frame - no second xlsx parse."""
    daily = load_production_frame()
    return daily[daily["NPD_WELL_BORE_NAME"] == well_id].sort_values(DATE)


# --------------------------------------------------------------------------
# 1. Field overview
# --------------------------------------------------------------------------


def field_overview(state: DashboardState) -> None:
    st.subheader("Field overview")
    snapshot = state.asset.snapshot()
    health = state.asset.health()
    clock = state.production_engine.simulated_time

    if snapshot.empty or clock is None:
        st.info("Press **Play** in the sidebar to start the production replay.")
        return

    oil = pd.to_numeric(snapshot.get("oil"), errors="coerce").sum()
    water = pd.to_numeric(snapshot.get("water"), errors="coerce").sum()
    liquid = oil + water
    on_stream = int(pd.to_numeric(snapshot.get("uptime"), errors="coerce").gt(0).sum())

    strip = st.columns(5)
    strip[0].metric("Field oil", f"{_fmt(oil, 0)} Sm3/d")
    strip[1].metric("Field water", f"{_fmt(water, 0)} Sm3/d")
    strip[2].metric(
        "Field water cut", _fmt(water / liquid, 3) if liquid > 0 else "--"
    )
    strip[3].metric("Wells on stream", f"{on_stream} / {len(state.asset)}")
    strip[4].metric("Asset health", _fmt(health.index, 1), help=str(health))

    st.caption(f"Simulated production time: **{clock:%Y-%m-%d}**")
    st.divider()

    columns = st.columns(len(state.asset))
    for column, (well_id, well) in zip(columns, sorted(state.asset.wells.items()), strict=True):
        report = well.health()
        with column:
            st.plotly_chart(
                charts.health_gauge(well_id, report.index, report.status),
                width="stretch",
                key=f"gauge_{well_id}",
            )
            if report.reasons:
                # The capping reason is the useful half of a red light.
                st.caption(report.reasons[0])

    st.plotly_chart(
        charts.field_production_bars(snapshot), width="stretch", key="field_bars"
    )


# --------------------------------------------------------------------------
# 2. Per-well production vs forecast
# --------------------------------------------------------------------------


#: The naive baseline each regime is scored against, matching the ``_best``
#: calls in :mod:`src.forecasting.pipeline`.
BASELINES = {"one_step": "persistence", "multi_step": "last_value"}


def selected_model(
    manifest: dict, regime: str
) -> tuple[str | None, dict[str, float], dict[str, float]]:
    """The model the pipeline chose for ``regime``, its metrics, the baseline's.

    The name is read from ``best_<regime>`` rather than re-ranked here, so the
    panel reports whatever the pipeline actually settled on. It is ``None``
    when no candidate beat the baseline, which is a finding rather than a
    missing artefact: ``_best`` in :mod:`src.forecasting.pipeline` returns
    ``None`` on purpose so the record can say "nothing worked here" instead of
    endorsing the least bad model.
    """
    table = (manifest.get("metrics") or {}).get(regime) or {}
    baseline = table.get(BASELINES[regime]) or {}
    best = manifest.get(f"best_{regime}") or None
    metrics = (table.get(best) or {}) if best else {}
    return best, metrics, baseline


def production_panel(state: DashboardState, well_id: str) -> None:
    st.subheader(f"Production - {well_id}")
    history = _well_history(well_id)
    paths = forecast_paths(state.settings, well_id)

    predictions = None
    manifest: dict = {}
    label: str | None = None
    chosen: str | None = None
    if paths["predictions"].is_file() and paths["manifest"].is_file():
        frame = load_saved_predictions(str(paths["predictions"]))
        predictions = frame[frame["regime"] == "one_step"] if "regime" in frame else frame
        manifest = load_manifest(str(paths["manifest"]))

    if predictions is None:
        st.warning(
            f"**No forecast model fitted for {well_id}.** All five producers "
            "were fitted, so this means the artefacts are missing rather than "
            "the well being unsupported. Refit with `run_all_producers()` in "
            "`src.forecasting.pipeline`, or `run_well(well_id)` for just this "
            "one."
        )
    else:
        best, metrics, baseline = selected_model(manifest, "one_step")
        if best is None:
            # 15/9-F-11 lands here: every challenger scored negative skill, so
            # the deployable answer is the naive one, and the panel should show
            # its numbers rather than a rejected model's.
            shown = baseline
            label = f"{BASELINES['one_step']} (baseline)"
            st.info(
                f"**No model beat persistence on {well_id}.** Every candidate "
                "fitted here scored negative skill against it, so the pipeline "
                "declined to name a winner. The figures below are the "
                "baseline's own: tomorrow equals today."
            )
            chosen = BASELINES["one_step"]
        else:
            shown = metrics
            label = best
            chosen = best

        # The parquet holds every candidate, five rows per date. Narrowing
        # here is what keeps the chart a forecast rather than a sawtooth
        # between five models.
        if "model" in predictions.columns:
            predictions = predictions[predictions["model"] == chosen]

        row = st.columns(4)
        row[0].metric("R2 (hold-out, 1-step)", _fmt(shown.get("R2"), 3))
        row[1].metric("MAE", f"{_fmt(shown.get('MAE'), 2)} Sm3/d")
        row[2].metric("RMSE", f"{_fmt(shown.get('RMSE'), 2)} Sm3/d")
        row[3].metric(
            "Skill vs persistence", _fmt(shown.get("skill_vs_persistence"), 3),
            help="Fraction of the naive baseline's squared error removed. "
                 f"Persistence alone scores R2 {_fmt(baseline.get('R2'), 3)} on "
                 "this well, so this is the number that says whether the model "
                 "earned its complexity.",
        )
        st.caption(
            f"Metrics shown are **{label}**, one step ahead on the hold-out "
            f"split from {manifest.get('split_date', 'the split date')}."
        )

    st.plotly_chart(
        charts.forecast_chart(history, predictions, well_id, model_label=chosen),
        width="stretch",
        key=f"forecast_{well_id}",
    )
    if predictions is not None and not predictions.empty:
        st.plotly_chart(
            charts.residual_chart(predictions), width="stretch",
            key=f"resid_{well_id}",
        )
        multi_best, multi_metrics, _ = selected_model(manifest, "multi_step")
        if multi_best is None:
            horizon = "No model beat a flat line over a 90-day horizon here."
        else:
            horizon = (
                f"Over a 90-day horizon the best model is {multi_best}, at R2 "
                f"{_fmt(multi_metrics.get('R2'), 3)} and skill "
                f"{_fmt(multi_metrics.get('skill_vs_last_value'), 3)} against a "
                "flat line."
            )
        st.caption(
            "One-step-ahead: each day is predicted knowing the previous day's "
            f"truth. {horizon}"
        )


# --------------------------------------------------------------------------
# 3. Live drilling
# --------------------------------------------------------------------------


def _anomaly_at(scores: pd.DataFrame, timestamp) -> pd.Series | None:
    """The scored bin at or before ``timestamp``."""
    if scores.empty or timestamp is None:
        return None
    index = scores.index
    stamp = pd.Timestamp(timestamp)
    if getattr(index, "tz", None) is not None and stamp.tzinfo is None:
        stamp = stamp.tz_localize(index.tz)
    elif getattr(index, "tz", None) is None and stamp.tzinfo is not None:
        stamp = stamp.tz_localize(None)
    earlier = scores.loc[:stamp]
    return earlier.iloc[-1] if len(earlier) else None


def _event_jump(state: DashboardState, engine) -> None:
    """Jump the drilling clock to a chosen anomaly event.

    Without this the banner is unreachable in practice. Events run 3-13 bins
    (30-130 seconds); any playback rate fast enough to cross a 19-day log
    steps straight over them, so the alert never renders however long you
    watch. Seeking near the event and dropping to the review speed is the
    only way to actually see one fire.

    The lead is computed per jump rather than fixed, because the replay only
    renders every ``stride``-th bin after a seek: see ``event_lead_bins``.
    """
    paths = anomaly_paths(state.settings)
    if not paths["events"].is_file():
        return
    events = load_anomaly_events(str(paths["events"]))
    if events.empty:
        return

    labels = {
        f"#{int(r.event_id)}  {r.start:%m-%d %H:%M:%S}  "
        f"score {r.peak_score:.3f}  [{r.detectors}]": r
        for r in events.itertuples()
    }
    left, right = st.columns([3, 1])
    choice = left.selectbox(
        "Jump to a flagged event", ["--"] + list(labels), key="event_jump"
    )
    if right.button("Go", width="stretch") and choice != "--":
        row = labels[choice]
        # Phased against the stride this refresh interval will play at, so a
        # frame lands on the event's first bin rather than straddling it.
        bins = event_lead_bins(REVIEW_SPEED, state.refresh_interval)
        lead = pd.Timedelta(seconds=bins * DRILLING_BIN_SECONDS)
        engine.seek(pd.Timestamp(row.start) - lead)
        state.drilling_buffer.clear()
        # The lead above decides whether the event is rendered at all; this
        # keeps the stride small so more than its first bin is. The sidebar
        # assigns the slider's speed onto the engine on every rerun, so setting
        # ``engine.speed`` here was overwritten before the next refresh - ask
        # the sidebar for the speed instead, which also keeps the slider
        # honest about how fast the replay is now running.
        st.session_state["_drill_speed_request"] = REVIEW_SPEED_LABEL
        engine.speed = REVIEW_SPEED
        state.drilling_speed = REVIEW_SPEED
        engine.start()
        st.rerun()


def drilling_panel(state: DashboardState) -> None:
    st.subheader(f"Live drilling - {DRILLING_WELL}")
    # Opening this panel is what pays for the resample, once per process.
    engine = state.ensure_drilling()
    clock = engine.simulated_time
    latest = state.drilling_buffer.latest()

    # Before the early return: jumping to an event is how you would *start*
    # reviewing, so it must be reachable from a stopped clock.
    _event_jump(state, engine)

    if latest is None or clock is None:
        st.info(
            "Press **Play (drilling)** in the sidebar to start the replay, or "
            "jump straight to a flagged event above."
        )
        return

    st.caption(
        f"Simulated drilling time: **{clock:%Y-%m-%d %H:%M:%S}** "
        f"(independent of the production clock)"
    )

    paths = anomaly_paths(state.settings)
    if paths["scores"].is_file():
        scores = load_anomaly_scores(str(paths["scores"]))
        row = _anomaly_at(scores, clock)
        if row is not None and bool(row.get("combined_flag", False)):
            fired = [
                name.replace("_flag", "")
                for name in ("iforest_flag", "ae_flag", "spc_flag", "stuck_pipe_flag")
                if bool(row.get(name, False))
            ]
            st.error(
                f"**ANOMALY FLAGGED** at {clock:%Y-%m-%d %H:%M:%S} - "
                f"combined score {_fmt(row.get('combined_score'), 3)}, "
                f"detectors: {', '.join(fired) or COMBINED_ONLY_LABEL}",
                icon=":material/warning:",
            )
        elif row is not None and not bool(row.get("is_drilling", False)):
            st.info(
                "Not on bottom - tripping, circulating or connecting. Detector "
                "flags are confined to drilling, the regime they were trained on.",
                icon=":material/info:",
            )
        else:
            st.success("No anomaly flagged in this bin.", icon=":material/check_circle:")
    else:
        st.warning(
            "No persisted anomaly run found. Run `detect_anomalies()` in "
            "`src.anomaly.pipeline` to populate the alert banner."
        )

    st.plotly_chart(
        charts.drilling_gauges(dict(latest.payload)),
        width="stretch",
        key="drill_gauges",
    )

    window = state.drilling_buffer.frame()
    if not window.empty:
        st.plotly_chart(
            charts.drilling_trend(window, list(charts.GAUGE_SPECS)),
            width="stretch",
            key="drill_trend",
        )

    if paths["events"].is_file():
        events = load_anomaly_events(str(paths["events"]))
        with st.expander(f"Anomaly events from the completed run ({len(events)})"):
            st.dataframe(events, width="stretch", hide_index=True)
            st.caption(
                "The largest event reads as a connection: hookload dropping "
                "107 to 70 kkgf as the string is set in slips, RPM 103 to 0, "
                "mud flow 3,400 to 0, everything restoring six minutes later. "
                "An operational transition, not a fault. Unsupervised detection "
                "finds unfamiliar; a human decides whether unfamiliar means "
                "wrong."
            )


# --------------------------------------------------------------------------
# 4. KPI panels
# --------------------------------------------------------------------------


def kpi_panel(state: DashboardState, well_id: str) -> None:
    st.subheader(f"Condition indicators - {well_id}")
    frame = state.recorder.frame(well_id)

    if frame.empty:
        st.info("Press **Play** in the sidebar; KPIs accumulate as ticks arrive.")
        return

    st.caption(f"{len(frame):,} replayed periods recorded for this well.")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            charts.kpi_series(
                frame, "water_cut", title="Water cut", unit="fraction",
                colour=charts.WATER_COLOUR, reference=0.65,
                reference_label="0.65 = health band midpoint",
            ),
            width="stretch", key=f"wc_{well_id}",
        )
        st.plotly_chart(
            charts.kpi_series(
                frame, "uptime", title="Uptime", unit="fraction",
                colour=charts.OIL_COLOUR, reference=0.95, reference_label="0.95 = full marks",
            ),
            width="stretch", key=f"up_{well_id}",
        )
    with right:
        st.plotly_chart(
            charts.kpi_series(
                frame, "gor", title="Gas-oil ratio", unit="Sm3/Sm3",
                colour="#4a148c", reference=200.0, reference_label="200 = full marks",
            ),
            width="stretch", key=f"gor_{well_id}",
        )
        st.caption(
            ":warning: Volve's gas is **back-allocated from a field total** in "
            "proportion to oil - on 2015-06-30 all five producers report GOR "
            "within 0.002% of each other. This line tracks the field, not this "
            "well, and cannot explain why one well differs from another."
        )

    st.plotly_chart(
        charts.health_series(frame), width="stretch", key=f"health_{well_id}"
    )

    report = state.asset.wells[well_id].health()
    with st.expander("How this health index is built"):
        st.write(
            {
                "index": round(report.index, 2) if not math.isnan(report.index) else None,
                "status": report.status,
                "components (0-100)": {k: round(v, 1) for k, v in report.components.items()},
                "weights applied": {k: round(v, 3) for k, v in report.weights_used.items()},
                "notes": report.reasons,
            }
        )
