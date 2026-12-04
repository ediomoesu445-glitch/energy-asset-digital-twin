"""Energy Asset Digital Twin - Streamlit dashboard.

Run with::

    streamlit run app/main.py

Two replay engines drive this, not one. Production ticks once per well per day
across 3,379 days; drilling ticks every ten seconds across 19 days. The rates
differ by a factor of 8,640, so no single playback speed makes both watchable,
and each panel states which clock it is showing.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Streamlit puts the script's own directory on sys.path, not the repo root, so
# `src` and `app` are both unimportable without this. It has to run before the
# project imports below.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402

from app import panels  # noqa: E402
from app.state import (  # noqa: E402
    DAY_PER_SECOND,
    DRILLING_BIN_RULE,
    HOUR_PER_SECOND,
    PRODUCERS,
    SPEED_PRESETS,
    DashboardState,
    drilling_grid_path,
    get_state,
    reset_state,
)

PANELS = (
    "Field overview",
    "Production vs forecast",
    "Live drilling",
    "Condition indicators",
)

#: st.fragment landed as experimental first; support both spellings and fall
#: back to a manual advance button if neither exists.
_FRAGMENT = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)


def sidebar(state: DashboardState) -> dict:
    """Controls. Returns the current selections."""
    st.sidebar.title("Volve digital twin")
    st.sidebar.caption("Equinor Volve open dataset - non-commercial PoC")

    panel = st.sidebar.radio("Panel", PANELS, index=0)
    well_id = st.sidebar.selectbox("Well", PRODUCERS, index=0)

    st.sidebar.divider()
    st.sidebar.subheader("Production replay")
    production_speed = st.sidebar.select_slider(
        "Speed", options=list(SPEED_PRESETS), value="1 day / sec", key="prod_speed"
    )
    state.production_engine.speed = SPEED_PRESETS[production_speed]

    controls = st.sidebar.columns(3)
    if controls[0].button("Play", key="prod_play", width="stretch"):
        state.production_engine.start()
    if controls[1].button("Pause", key="prod_pause", width="stretch"):
        state.production_engine.pause()
    if controls[2].button("Reset", key="prod_reset", width="stretch"):
        state.production_engine.reset()
        state.recorder.rows.clear()
        state.production_buffer.clear()

    engine = state.production_engine
    st.sidebar.progress(
        min(max(engine.progress, 0.0), 1.0),
        text=f"{engine.state.value} - {engine.sequence:,}/{len(engine.source):,} ticks",
    )
    if engine.simulated_time is not None:
        st.sidebar.caption(f"Sim time: {engine.simulated_time:%Y-%m-%d}")

    st.sidebar.divider()
    st.sidebar.subheader("Drilling replay")
    # Jumping to an event asks for the review speed, because every other preset
    # strides over a 3-13 bin event. Streamlit forbids writing a widget's key
    # once that widget exists, and the panel runs after this sidebar, so the
    # request is parked under a private key and applied here - before the
    # slider is built - on the rerun that follows. Writing it straight onto
    # ``drill.speed`` from the panel did nothing: the assignment below runs
    # first on every rerun and overwrote it.
    requested = st.session_state.pop("_drill_speed_request", None)
    if requested is not None:
        st.session_state["drill_speed"] = requested
    drilling_speed = st.sidebar.select_slider(
        "Speed ", options=list(SPEED_PRESETS), value="1 hour / sec", key="drill_speed"
    )
    state.drilling_speed = SPEED_PRESETS[drilling_speed]

    # Selecting the drilling panel builds the stream here, before the controls
    # are drawn. Building it inside the panel instead left the sidebar a rerun
    # behind, showing "press Play" with no Play button to press.
    if panel == PANELS[2] and not state.drilling_ready:
        state.ensure_drilling()

    if not state.drilling_ready:
        # Resampling 419,747 rows takes about a minute, so it is not paid until
        # someone actually wants the drilling stream. A deployment ships the
        # grid ready-resampled, and then this is only a parquet read, so the
        # caption should not threaten a wait that will not happen.
        stored = drilling_grid_path(state.settings, DRILLING_BIN_RULE).is_file()
        cost = "a moment" if stored else "one-off, ~1 min"
        st.sidebar.caption(
            "Drilling stream not loaded. Open the **Live drilling** panel, or "
            f"load it here ({cost})."
        )
        if st.sidebar.button("Load drilling stream", width="stretch"):
            state.ensure_drilling()
            st.rerun()
    else:
        drill = state.drilling_engine
        drill.speed = state.drilling_speed
        drill_controls = st.sidebar.columns(3)
        if drill_controls[0].button("Play", key="drill_play", width="stretch"):
            drill.start()
        if drill_controls[1].button("Pause", key="drill_pause", width="stretch"):
            drill.pause()
        if drill_controls[2].button("Reset", key="drill_reset", width="stretch"):
            drill.reset()
            state.drilling_buffer.clear()
        st.sidebar.progress(
            min(max(drill.progress, 0.0), 1.0),
            text=f"{drill.state.value} - {drill.sequence:,}/{len(drill.source):,} bins",
        )
        if drill.simulated_time is not None:
            st.sidebar.caption(f"Sim time: {drill.simulated_time:%Y-%m-%d %H:%M:%S}")

    st.sidebar.divider()
    st.sidebar.subheader("Refresh")
    interval = st.sidebar.slider("Seconds per refresh", 0.5, 5.0, 1.0, 0.5)
    # The jump handler needs this to phase its lead-in against the stride one
    # refresh covers, and it runs in the panel, which never sees `options`.
    state.refresh_interval = interval
    st.sidebar.caption(
        "Speed sets how much history each refresh covers. The caps below only "
        "bound how much work one refresh may do."
    )
    production_ticks = st.sidebar.slider(
        "Max production ticks / refresh", 1, 200, 50
    )
    drilling_ticks = st.sidebar.slider(
        "Max drilling bins / refresh", 1, 20_000, 4_000, step=100
    )

    if st.sidebar.button("Rebuild session", width="stretch"):
        reset_state()
        st.rerun()

    return {
        "panel": panel,
        "well_id": well_id,
        "interval": interval,
        "production_ticks": production_ticks,
        "drilling_ticks": drilling_ticks,
    }


def advance(state: DashboardState, options: dict) -> None:
    """Move both clocks on by one refresh worth of *simulated time*.

    Speed is simulated seconds per real second, so one refresh should cover
    ``speed x interval`` of history regardless of how densely that stream is
    sampled - a day of production is 5 ticks and a day of drilling is 8,640.

    Advancing by a tick count instead is what made the Speed slider inert:
    the engines are built with ``max_wait_seconds=0`` so they never sleep (a
    sleeping engine would block Streamlit's worker and freeze the page), which
    left ``speed`` affecting nothing at all.
    """
    interval = options["interval"]
    state.production_engine.advance_seconds(
        state.production_engine.speed * interval,
        max_ticks=options["production_ticks"],
    )
    if state.drilling_ready:
        state.drilling_engine.advance_seconds(
            state.drilling_engine.speed * interval,
            max_ticks=options["drilling_ticks"],
        )


def render(state: DashboardState, options: dict) -> None:
    panel = options["panel"]
    if panel == PANELS[0]:
        panels.field_overview(state)
    elif panel == PANELS[1]:
        panels.production_panel(state, options["well_id"])
    elif panel == PANELS[2]:
        panels.drilling_panel(state)
    else:
        panels.kpi_panel(state, options["well_id"])


def _bootstrap() -> None:
    """Make sure the artefacts exist before anything tries to read them.

    A local run already has them, so this returns at once and touches no
    network. A deployed clone has neither ``data/`` nor fitted ``models/``,
    because both are gitignored and the dataset is not committed, so the serve
    bundle is fetched once - see ``app/bootstrap.py``.
    """
    from app.bootstrap import SKIPPED, ensure_artefacts

    try:
        status = ensure_artefacts()
    except Exception as error:
        # Surfaced rather than swallowed: with no artefacts nothing renders,
        # and a blank dashboard with no explanation reads as a code fault.
        st.error(
            "**Could not prepare the data bundle.**\n\n"
            f"```\n{error}\n```\n\n"
            "Check `VOLVE_BUNDLE_URL` and `VOLVE_BUNDLE_SHA256` in this app's "
            "secrets; `app/bootstrap.py` documents both."
        )
        st.stop()

    if status != SKIPPED:
        st.caption(f"Data bundle: {status}")


def main() -> None:
    st.set_page_config(
        page_title="Volve Digital Twin",
        page_icon=":material/oil_barrel:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    # Before anything reads the warehouse: a deployed clone starts empty.
    _bootstrap()

    state = get_state(
        production_speed=DAY_PER_SECOND, drilling_speed=HOUR_PER_SECOND
    )
    options = sidebar(state)

    st.title("Energy Asset Digital Twin")
    live = state.production_engine.is_running or (
        state.drilling_ready and state.drilling_engine.is_running
    )

    if _FRAGMENT is None:
        # Fallback: no fragment API, so advance manually.
        if st.button("Advance", type="primary"):
            advance(state, options)
            st.rerun()
        render(state, options)
        return

    @_FRAGMENT(run_every=options["interval"] if live else None)
    def live_view() -> None:
        if state.production_engine.is_running or (
            state.drilling_ready and state.drilling_engine.is_running
        ):
            advance(state, options)

        # Inside the fragment: the sidebar only redraws on a full rerun, so its
        # progress bar lags while this keeps advancing the clock.
        engine = state.production_engine
        status = [f"production {engine.state.value} {engine.sequence:,}/{len(engine.source):,}"]
        if state.drilling_ready:
            drill = state.drilling_engine
            status.append(f"drilling {drill.state.value} {drill.sequence:,}/{len(drill.source):,}")
        st.caption(" | ".join(status))

        render(state, options)

    live_view()

    if not live:
        st.caption(
            "Both replays are idle or paused. Press **Play** in the sidebar to "
            "start the clocks; the panel then refreshes on its own."
        )


main()
