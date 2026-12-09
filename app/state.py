"""Session state and cached loaders for the dashboard.

Streamlit re-executes the whole script on every interaction, so anything that
must survive (the twin, the replay engines, the KPI history) lives in
``st.session_state``, and anything expensive to load is cached.

**Two engines, deliberately.** Production ticks once per well per day across
3,379 days; drilling ticks every 10 seconds across 19 days. The rates differ by
a factor of 8,640, so no single playback speed makes both watchable. They run
on separate clocks, and every panel labels which clock it is showing.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.config import Settings, load_settings
from src.streaming.buffer import RollingBuffer
from src.streaming.engine import (
    DAY_PER_SECOND,
    HOUR_PER_SECOND,
    MONTH_PER_SECOND,
    WEEK_PER_SECOND,
    ReplayEngine,
)
from src.streaming.publishers import (
    BufferPublisher,
    CompositePublisher,
    TwinPublisher,
)
from src.streaming.sources import FrameSource
from src.streaming.tick import Tick
from src.twin.asset import Asset

PRODUCERS: tuple[str, ...] = (
    "15/9-F-12",
    "15/9-F-14",
    "15/9-F-11",
    "15/9-F-15 D",
    "15/9-F-1 C",
)

#: Replay window. The full 3,379-day record is too long for a demo; this
#: stretch has every well on stream and F-14 watering out, so the traffic
#: lights actually differ.
REPLAY_START = "2015-01-01"
REPLAY_END = "2016-09-17"

DRILLING_WELL = "15/9-F-9 A"

#: Drilling bins are 10 seconds wide, so this is real time for the drilling
#: log: one bin per refresh at the default interval. It exists because a
#: flagged event runs 3-13 bins, and every faster preset strides over it -
#: even "1 hour / sec" covers 360 bins per second.
REVIEW_SPEED = 10.0
REVIEW_SPEED_LABEL = "10 sec / sec"

SPEED_PRESETS: dict[str, float] = {
    REVIEW_SPEED_LABEL: REVIEW_SPEED,
    "1 hour / sec": HOUR_PER_SECOND,
    "1 day / sec": DAY_PER_SECOND,
    "1 week / sec": WEEK_PER_SECOND,
    "30 days / sec": MONTH_PER_SECOND,
}

#: Resample rule for the drilling log, and the same figure in seconds. The
#: replay's stride is counted in these bins, so the two have to agree.
DRILLING_BIN_RULE = "10s"
DRILLING_BIN_SECONDS = pd.Timedelta(DRILLING_BIN_RULE).total_seconds()

#: Fewest bins of run-up before a jumped-to event. The lead is rounded up from
#: here to a whole number of strides, so in practice it is this or a little
#: more - never less.
MIN_EVENT_LEAD_BINS = 6


def replay_stride_bins(
    speed: float, interval: float, bin_seconds: float = DRILLING_BIN_SECONDS
) -> int:
    """How many bins one refresh advances the drilling replay.

    ``advance_seconds`` emits until simulated time has moved on by
    ``speed * interval``, stopping at the first bin at or past that - a
    ceiling division, and never fewer than one bin.
    """
    return max(1, math.ceil(speed * interval / bin_seconds))


def event_lead_bins(
    speed: float,
    interval: float,
    *,
    minimum: int = MIN_EVENT_LEAD_BINS,
    bin_seconds: float = DRILLING_BIN_SECONDS,
) -> int:
    """Run-up before a jumped-to event, phased so a refresh lands on it.

    After a seek the replay renders bins ``S+stride``, ``S+2*stride``, ... and
    nothing in between, so an event at ``S+lead`` is displayed only when
    ``lead`` is a whole multiple of the stride. Phase, not distance, is what
    decides whether the banner is seen.

    A fixed lead hid this: at the default one-second refresh the stride is one
    bin and every bin is rendered, so any lead worked. Widen the refresh to
    five seconds and the stride becomes five bins, at which point a lead of
    six renders the bin before the event and then the bin after it - a
    three-bin event falls clean through the gap, however long you watch.
    """
    stride = replay_stride_bins(speed, interval, bin_seconds)
    return stride * max(1, math.ceil(minimum / stride))


KPI_HISTORY_MAX = 4_000


# --------------------------------------------------------------------------
# KPI history, recorded through the publisher protocol
# --------------------------------------------------------------------------


@dataclass
class KpiRecorder:
    """Records each well's KPIs as ticks land.

    Panel 4 needs water cut, GOR, uptime and health *over time*, but the twin
    holds only current state. Rather than teach the twin to keep history, this
    implements the same two-method ``TickPublisher`` protocol the engine
    already speaks and is appended *after* ``TwinPublisher`` in the composite,
    so every tick it sees has the twin already updated.
    """

    asset: Asset
    maxlen: int = KPI_HISTORY_MAX
    rows: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=KPI_HISTORY_MAX))

    def publish(self, tick: Tick) -> None:
        well = self.asset.wells.get(tick.entity_id)
        if well is None:
            return
        report = well.health()
        indicators = well.indicators()
        self.rows.append(
            {
                "timestamp": tick.timestamp,
                "well_id": tick.entity_id,
                "water_cut": indicators.get("water_cut"),
                "gor": indicators.get("gor"),
                "uptime": indicators.get("uptime"),
                "oil": well.state.oil,
                "water": well.state.water,
                "health_index": report.index,
                "status": report.status,
            }
        )

    def close(self) -> None:
        return None

    def frame(self, well_id: str | None = None) -> pd.DataFrame:
        if not self.rows:
            return pd.DataFrame()
        frame = pd.DataFrame(list(self.rows))
        if well_id is not None:
            frame = frame[frame["well_id"] == well_id]
        return frame.reset_index(drop=True)


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading configuration...")
def get_settings() -> Settings:
    return load_settings()


def _stamp(path: str | Path) -> float:
    """Modification time, used as part of every file-backed cache key.

    Streamlit keys a cache on the arguments it is given, so a loader taking
    only a path keeps serving the old contents after the file underneath is
    regenerated - the path never changed. Re-running detection or ingestion
    under a live dashboard did exactly that, and the only cure was restarting
    the server.

    Passing mtime alongside the path means a regenerated artefact is a
    different cache entry. Missing files stamp 0.0 so a not-yet-generated
    artefact caches its absence and picks itself up once written.
    """
    candidate = Path(path)
    try:
        return candidate.stat().st_mtime
    except OSError:
        return 0.0


@st.cache_data(show_spinner="Loading production history...")
def _read_production_frame(warehouse: str, mtime: float) -> pd.DataFrame:
    """Daily production, read from the warehouse rather than the workbook.

    ``load_daily_production`` re-parses the .xlsx with openpyxl, which costs
    20 s; the warehouse holds the identical 15,634 rows and the same columns
    and answers in 0.62 s. The workbook stays the source of truth for
    ingestion - this is the read path, and it was being paid twice per
    session before this cache existed.
    """
    from src.ingestion.warehouse import connect

    con = connect(get_settings(), read_only=True)
    try:
        frame = con.execute('SELECT * FROM "daily_production"').fetch_df()
    finally:
        con.close()
    frame["DATEPRD"] = pd.to_datetime(frame["DATEPRD"], errors="coerce")
    return frame.sort_values(["NPD_WELL_BORE_NAME", "DATEPRD"]).reset_index(drop=True)


def load_production_frame() -> pd.DataFrame:
    """Daily production, re-read when the warehouse is rebuilt."""
    warehouse = get_settings().paths.warehouse
    return _read_production_frame(str(warehouse), _stamp(warehouse))


@st.cache_data(show_spinner="Resampling the drilling log (one-off, ~1 min)...")
def _read_drilling_grid(bin_size: str, well_id: str, mtime: float) -> pd.DataFrame:
    """The drilling log on a regular grid.

    Cached at process level because it is the single most expensive thing the
    dashboard touches: 419,747 raw rows resampled to 163,928 bins. Doing it in
    the first render path blocked first paint for over a minute, which is why
    the drilling stream is also built lazily - see ``ensure_drilling``.
    """
    return resample_drilling_grid(get_settings(), bin_size, well_id)


def resample_drilling_grid(
    settings: Settings, bin_size: str, well_id: str
) -> pd.DataFrame:
    """Resample the warehouse drilling log onto a regular grid.

    Deliberately outside the cached wrapper, so the bundle builder can produce
    exactly the frame the dashboard would have computed itself - see
    ``scripts/build_serve_bundle.py``. Two implementations would mean a shipped
    grid could stop matching what the app expects, so there is only this one.
    """
    from src.anomaly.features import build_features, load_drilling_frame
    from src.ingestion.warehouse import connect
    from src.streaming.tick import WELL_COLUMN

    con = connect(settings, read_only=True)
    try:
        raw = load_drilling_frame(con)
    finally:
        con.close()
    features = build_features(raw, bin_size=bin_size)
    frame = features.frame.reset_index().rename(columns={"time_s": "timestamp"})
    frame[WELL_COLUMN] = well_id
    return frame


def drilling_grid_path(settings: Settings, bin_size: str) -> Path:
    """Where a precomputed drilling grid lives, when one has been built.

    The resample is deterministic, so a deployment can ship its result rather
    than redo it on every cold start. ``scripts/build_serve_bundle.py`` writes
    this file, and serving it is what makes the dashboard viable on a small
    host: loading 419,747 raw rows in order to resample them does not fit a
    sub-gigabyte memory budget.
    """
    return settings.paths.processed_dir / f"drilling_grid_{bin_size}.parquet"


@st.cache_data(show_spinner="Loading the drilling grid...")
def _read_stored_drilling_grid(path: str, mtime: float) -> pd.DataFrame:
    """A grid written by the bundle builder, read instead of resampling."""
    frame = pd.read_parquet(path)
    if "timestamp" in frame.columns:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    return frame


def load_drilling_grid(bin_size: str, well_id: str) -> pd.DataFrame:
    """Resampled drilling log, from the stored grid when there is one.

    Falls back to resampling the warehouse, so a fresh clone and ordinary
    local development keep working with no bundle present.
    """
    settings = get_settings()
    stored = drilling_grid_path(settings, bin_size)
    if stored.is_file():
        return _read_stored_drilling_grid(str(stored), _stamp(stored))
    return _read_drilling_grid(bin_size, well_id, _stamp(settings.paths.warehouse))


@st.cache_data(show_spinner="Loading anomaly scores...")
def _read_anomaly_scores(path: str, mtime: float) -> pd.DataFrame:
    """The persisted anomaly run: 163,928 bins x 42 columns, ~7.7 MB.

    Cached because re-reading it on every fragment rerun would make the
    drilling panel unusable.
    """
    frame = pd.read_parquet(path)
    if not isinstance(frame.index, pd.DatetimeIndex):
        for candidate in ("time_s", "timestamp"):
            if candidate in frame.columns:
                frame = frame.set_index(pd.to_datetime(frame[candidate]))
                break
    return frame


@st.cache_data(show_spinner="Loading anomaly events...")
def _read_anomaly_events(path: str, mtime: float) -> pd.DataFrame:
    events = pd.read_csv(path)
    for column in ("start", "end"):
        if column in events.columns:
            events[column] = pd.to_datetime(events[column], errors="coerce")
    return events


@st.cache_data(show_spinner="Loading saved forecast...")
def _read_saved_predictions(path: str, mtime: float) -> pd.DataFrame:
    """One-step predictions persisted by the forecasting pipeline."""
    frame = pd.read_parquet(path)
    if "DATEPRD" in frame.columns:
        frame["DATEPRD"] = pd.to_datetime(frame["DATEPRD"], errors="coerce")
    return frame


@st.cache_data(show_spinner="Loading model manifest...")
def _read_manifest(path: str, mtime: float) -> dict[str, Any]:
    import json

    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_anomaly_scores(path: str) -> pd.DataFrame:
    """Anomaly scores, re-read when a detection run rewrites them."""
    return _read_anomaly_scores(path, _stamp(path))


def load_anomaly_events(path: str) -> pd.DataFrame:
    """Anomaly events, re-read when a detection run rewrites them."""
    return _read_anomaly_events(path, _stamp(path))


def load_saved_predictions(path: str) -> pd.DataFrame:
    """Saved forecasts, re-read when the forecasting pipeline reruns."""
    return _read_saved_predictions(path, _stamp(path))


def load_manifest(path: str) -> dict[str, Any]:
    """Model manifest, re-read when the forecasting pipeline reruns."""
    return _read_manifest(path, _stamp(path))


def anomaly_paths(settings: Settings) -> dict[str, Path]:
    from src.forecasting.registry import well_slug

    base = settings.paths.models_dir / well_slug(DRILLING_WELL) / "anomaly"
    return {
        "scores": base / "scores.parquet",
        "events": base / "events.csv",
        "agreement": base / "detector_agreement.csv",
    }


def forecast_paths(settings: Settings, well_id: str) -> dict[str, Path]:
    from src.forecasting.registry import well_slug

    base = settings.paths.models_dir / well_slug(well_id)
    return {
        "predictions": base / "predictions_one_step.parquet",
        "manifest": base / "manifest.json",
        "model": base / "xgboost.ubj",
    }


# --------------------------------------------------------------------------
# Session bootstrap
# --------------------------------------------------------------------------


@dataclass
class DashboardState:
    """Everything the dashboard mutates across reruns."""

    settings: Settings
    asset: Asset
    production_engine: ReplayEngine
    production_buffer: RollingBuffer
    recorder: KpiRecorder
    drilling_speed: float
    drilling_engine: ReplayEngine | None = None
    drilling_buffer: RollingBuffer | None = None
    #: Seconds per refresh, mirrored from the sidebar so the jump handler can
    #: work out the stride it is about to play at.
    refresh_interval: float = 1.0

    @property
    def drilling_ready(self) -> bool:
        return self.drilling_engine is not None

    def ensure_drilling(self) -> ReplayEngine:
        """Build the drilling stream on first use.

        Deferred deliberately: resampling the log costs about a minute, and
        paying it before the field overview can paint made the whole dashboard
        look broken on load. Where a precomputed grid has been shipped the
        cost is only a parquet read, but the frame is still large enough that
        the deferral earns its keep.
        """
        if self.drilling_engine is None:
            frame = load_drilling_grid(DRILLING_BIN_RULE, DRILLING_WELL)
            self.drilling_buffer = RollingBuffer(maxlen=3_000)
            self.drilling_engine = ReplayEngine(
                FrameSource(frame, time_column="timestamp"),
                speed=self.drilling_speed,
                max_wait_seconds=0.0,
                publisher=BufferPublisher(self.drilling_buffer),
            )
        return self.drilling_engine


def _build_state(production_speed: float, drilling_speed: float) -> DashboardState:
    settings = get_settings()
    asset = Asset.from_warehouse("VOLVE", settings=settings, well_ids=PRODUCERS)

    production_buffer = RollingBuffer(maxlen=3_000)
    recorder = KpiRecorder(asset)
    daily = load_production_frame()
    window = daily[
        daily["NPD_WELL_BORE_NAME"].isin(PRODUCERS)
        & daily["DATEPRD"].between(pd.Timestamp(REPLAY_START), pd.Timestamp(REPLAY_END))
    ]
    production_engine = ReplayEngine(
        FrameSource(window),
        speed=production_speed,
        # The dashboard paces itself through the fragment interval; the engine
        # must not also block the Streamlit worker, so waits are capped hard.
        max_wait_seconds=0.0,
        publisher=CompositePublisher(
            [TwinPublisher(asset), BufferPublisher(production_buffer), recorder]
        ),
    )

    return DashboardState(
        settings=settings,
        asset=asset,
        production_engine=production_engine,
        production_buffer=production_buffer,
        recorder=recorder,
        drilling_speed=drilling_speed,
    )


def get_state(
    *,
    production_speed: float = DAY_PER_SECOND,
    drilling_speed: float = HOUR_PER_SECOND,
) -> DashboardState:
    """Build the dashboard state once and reuse it across reruns."""
    if "dashboard" not in st.session_state:
        st.session_state.dashboard = _build_state(production_speed, drilling_speed)
    return st.session_state.dashboard


def reset_state() -> None:
    """Drop the session so the next rerun rebuilds everything from scratch."""
    st.session_state.pop("dashboard", None)
