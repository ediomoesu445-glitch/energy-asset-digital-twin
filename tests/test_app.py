"""Dashboard smoke tests.

Every figure is built and asserted on without starting a server, which is why
``app/charts.py`` holds no Streamlit calls. A broken chart should fail here in
milliseconds rather than as a blank panel someone notices during a demo.

``app/main.py`` is deliberately not imported: it calls ``main()`` at module
scope, as a Streamlit script must. It is parsed instead.
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import pytest

from app import charts

ROOT = Path(__file__).resolve().parents[1]

DATE = "DATEPRD"
WELL = "NPD_WELL_BORE_NAME"


@pytest.fixture
def history() -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE: pd.date_range("2015-01-01", periods=40, freq="D"),
            "BORE_OIL_VOL": range(400, 440),
        }
    )


@pytest.fixture
def predictions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE: pd.date_range("2015-01-01", periods=40, freq="D"),
            "y_true": range(400, 440),
            "y_pred": range(395, 435),
            "regime": "one_step",
        }
    )


@pytest.fixture
def kpi_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2015-01-01", periods=30, freq="D"),
            "well_id": "15/9-F-12",
            "water_cut": [0.6] * 30,
            "gor": [146.0] * 30,
            "uptime": [1.0] * 30,
            "health_index": [88.0] * 30,
        }
    )


# ==========================================================================
# Charts build, and carry what they claim to
# ==========================================================================


@pytest.mark.parametrize(
    ("index", "status"), [(92.0, "green"), (67.0, "amber"), (12.0, "red")]
)
def test_health_gauge_builds(index: float, status: str) -> None:
    figure = charts.health_gauge("15/9-F-12", index, status)
    assert isinstance(figure, go.Figure)
    assert figure.data[0].value == pytest.approx(index)
    assert figure.data[0].gauge.bar.color == charts.STATUS_COLOURS[status]


def test_health_gauge_survives_a_nan_index() -> None:
    """An unscoreable well must render, not crash the whole panel."""
    figure = charts.health_gauge("SYN-A", math.nan, "red")
    assert figure.data[0].value == 0


def test_forecast_chart_has_both_series(
    history: pd.DataFrame, predictions: pd.DataFrame
) -> None:
    figure = charts.forecast_chart(history, predictions, "15/9-F-12")
    names = [trace.name for trace in figure.data]
    assert "actual" in names
    assert any("forecast" in name for name in names)


def test_forecast_chart_without_a_model(history: pd.DataFrame) -> None:
    """Four of five wells have no forecaster; the chart still renders."""
    figure = charts.forecast_chart(history, None, "15/9-F-14")
    assert [trace.name for trace in figure.data] == ["actual"]


def test_forecast_chart_with_no_data_at_all() -> None:
    figure = charts.forecast_chart(pd.DataFrame(), None, "SYN-A")
    assert isinstance(figure, go.Figure)
    assert len(figure.data) == 0


def test_residual_chart_builds(predictions: pd.DataFrame) -> None:
    figure = charts.residual_chart(predictions)
    assert len(figure.data) == 1
    assert figure.data[0].y[0] == pytest.approx(5.0)  # 400 - 395


def test_drilling_gauges_cover_every_channel() -> None:
    readings = {
        "hookload": 92.0,
        "standpipe_pressure": 18_000.0,
        "surface_torque": 14.0,
        "rop": 25.0,
        "rpm": 120.0,
    }
    figure = charts.drilling_gauges(readings)
    assert len(figure.data) == len(charts.GAUGE_SPECS)
    assert figure.data[0].value == pytest.approx(92.0)


def test_drilling_gauges_tolerate_missing_channels() -> None:
    """Standpipe pressure is absent from 84% of bins; the gauge must still draw."""
    figure = charts.drilling_gauges({"hookload": 90.0})
    assert len(figure.data) == len(charts.GAUGE_SPECS)
    assert all(trace.value is not None for trace in figure.data)


def test_drilling_gauge_ranges_are_display_not_physical() -> None:
    """Scaled to what F-9A did, not to the plausibility caps used for masking."""
    from src.features.quality import PHYSICAL_RANGES

    _, _, gauge_max = charts.GAUGE_SPECS["rop"]
    assert gauge_max == 200.0
    assert PHYSICAL_RANGES["rop"][1] == 500.0
    assert gauge_max < PHYSICAL_RANGES["rop"][1]


def test_drilling_trend_builds() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2009-06-30", periods=50, freq="10s"),
            "hookload": [90.0] * 50,
            "rop": [25.0] * 50,
        }
    )
    figure = charts.drilling_trend(frame, ["hookload", "rop", "rpm"])
    assert len(figure.data) == 2, "only the present channels get a row"


def test_kpi_series_builds(kpi_frame: pd.DataFrame) -> None:
    figure = charts.kpi_series(kpi_frame, "water_cut", title="Water cut", reference=0.65)
    assert len(figure.data) == 1
    assert figure.layout.title.text == "Water cut"


def test_health_series_has_the_status_bands(kpi_frame: pd.DataFrame) -> None:
    figure = charts.health_series(kpi_frame)
    assert figure.layout.yaxis.range == (0, 100)
    assert len(figure.layout.shapes) == 3, "green / amber / red bands"


def test_field_production_bars(kpi_frame: pd.DataFrame) -> None:
    snapshot = pd.DataFrame(
        {"well_id": ["A", "B"], "oil": [400.0, 100.0], "water": [200.0, 900.0]}
    )
    figure = charts.field_production_bars(snapshot)
    assert len(figure.data) == 2


def test_empty_frames_never_raise() -> None:
    empty = pd.DataFrame()
    assert isinstance(charts.field_production_bars(empty), go.Figure)
    assert isinstance(charts.drilling_trend(empty, ["hookload"]), go.Figure)
    assert isinstance(charts.kpi_series(empty, "water_cut", title="x"), go.Figure)
    assert isinstance(charts.health_series(empty), go.Figure)


# ==========================================================================
# KPI recorder - the publisher that gives panel 4 its history
# ==========================================================================


def test_kpi_recorder_records_through_the_publisher_protocol() -> None:
    pytest.importorskip("streamlit")
    from app.state import KpiRecorder
    from src.streaming.publishers import CompositePublisher, TickPublisher, TwinPublisher
    from src.streaming.tick import Tick
    from src.twin.asset import Asset
    from src.twin.state import WellMetadata
    from src.twin.well import Well

    asset = Asset("SYN", [Well(WellMetadata(well_id="SYN-A", well_types="OP"))])
    recorder = KpiRecorder(asset)
    assert isinstance(recorder, TickPublisher)

    # Order matters: the twin must update before the recorder reads it.
    publisher = CompositePublisher([TwinPublisher(asset), recorder])
    for day in range(5):
        publisher.publish(
            Tick(
                sequence=day,
                timestamp=pd.Timestamp("2015-01-01") + pd.Timedelta(days=day),
                entity_id="SYN-A",
                payload={
                    "BORE_OIL_VOL": 400.0,
                    "BORE_GAS_VOL": 60_000.0,
                    "BORE_WAT_VOL": 200.0,
                    "ON_STREAM_HRS": 24.0,
                },
            )
        )

    frame = recorder.frame("SYN-A")
    assert len(frame) == 5
    assert frame["water_cut"].iloc[0] == pytest.approx(200.0 / 600.0)
    assert frame["gor"].iloc[0] == pytest.approx(150.0)
    assert frame["uptime"].iloc[0] == pytest.approx(1.0)
    assert frame["health_index"].between(0, 100).all()


def test_kpi_recorder_ignores_unknown_wells() -> None:
    pytest.importorskip("streamlit")
    from app.state import KpiRecorder
    from src.streaming.tick import Tick
    from src.twin.asset import Asset

    recorder = KpiRecorder(Asset("SYN"))
    recorder.publish(
        Tick(sequence=0, timestamp=pd.Timestamp("2015-01-01"), entity_id="NOPE")
    )
    assert recorder.frame().empty


def test_kpi_recorder_is_bounded() -> None:
    pytest.importorskip("streamlit")
    from app.state import KpiRecorder
    from src.twin.asset import Asset

    recorder = KpiRecorder(Asset("SYN"), maxlen=10)
    assert recorder.rows.maxlen is not None


# ==========================================================================
# The Streamlit script itself
# ==========================================================================


def test_main_parses_and_declares_four_panels() -> None:
    """Parsed, not imported: a Streamlit script runs on import by design."""
    source = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    assert isinstance(tree, ast.Module)

    panels_assigned = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(getattr(t, "id", None) == "PANELS" for t in node.targets)
    ]
    assert panels_assigned, "main.py must declare PANELS"
    assert len(panels_assigned[0].value.elts) == 4


def test_main_puts_repo_root_on_the_path_before_project_imports() -> None:
    """Streamlit adds app/ to sys.path, not the repo root, so `src` needs help."""
    source = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    assert "sys.path.insert" in source
    assert source.index("sys.path.insert") < source.index("from app import panels")


def test_panels_module_imports() -> None:
    pytest.importorskip("streamlit")
    from app import panels

    for name in ("field_overview", "production_panel", "drilling_panel", "kpi_panel"):
        assert callable(getattr(panels, name))


def test_launch_config_points_at_main() -> None:
    import json

    config = json.loads((ROOT / ".claude" / "launch.json").read_text(encoding="utf-8"))
    entry = config["configurations"][0]
    assert "app/main.py" in entry["runtimeArgs"]
    # 8502, not the default 8501: the other project in this workspace already
    # serves its own Streamlit app there.
    assert entry["port"] == 8502
    assert str(entry["port"]) in entry["runtimeArgs"]
    assert entry["name"] == "volve-twin-dashboard"


# ==========================================================================
# Cache keys carry mtime, so a regenerated artefact is re-read
# ==========================================================================


def test_stamp_changes_when_a_file_is_rewritten(tmp_path) -> None:
    pytest.importorskip("streamlit")
    import time

    from app.state import _stamp

    path = tmp_path / "scores.parquet"
    path.write_text("first", encoding="utf-8")
    before = _stamp(path)

    time.sleep(0.01)
    path.write_text("second", encoding="utf-8")
    after = _stamp(path)

    assert before > 0
    assert after != before, "a rewritten file must produce a different cache key"


def test_stamp_of_a_missing_file_is_zero(tmp_path) -> None:
    pytest.importorskip("streamlit")
    from app.state import _stamp

    assert _stamp(tmp_path / "not-here.parquet") == 0.0


def test_stamp_picks_up_a_file_created_later(tmp_path) -> None:
    """An artefact that does not exist yet must not cache its absence forever."""
    pytest.importorskip("streamlit")
    from app.state import _stamp

    path = tmp_path / "events.csv"
    assert _stamp(path) == 0.0
    path.write_text("event_id\n1\n", encoding="utf-8")
    assert _stamp(path) > 0.0


def test_regenerated_events_are_re_read(tmp_path) -> None:
    """The bug this fixes: re-running detection under a live dashboard left
    the old results on screen, because the path never changed."""
    pytest.importorskip("streamlit")
    import time

    from app.state import load_anomaly_events

    path = tmp_path / "events.csv"
    path.write_text(
        "event_id,start,end,detectors\n1,2009-07-03,2009-07-03,none\n", encoding="utf-8"
    )
    first = load_anomaly_events(str(path))
    assert list(first["detectors"]) == ["none"]

    time.sleep(0.01)
    path.write_text(
        "event_id,start,end,detectors\n"
        "1,2009-07-03,2009-07-03,spc\n"
        "2,2009-07-04,2009-07-04,combined-score only\n",
        encoding="utf-8",
    )
    second = load_anomaly_events(str(path))
    assert len(second) == 2, "the rewritten file must be re-read, not served stale"
    assert list(second["detectors"]) == ["spc", "combined-score only"]


def test_unchanged_file_still_hits_the_cache(tmp_path) -> None:
    """mtime must not defeat caching for a file nobody touched."""
    pytest.importorskip("streamlit")
    from app.state import _stamp, load_anomaly_events

    path = tmp_path / "events.csv"
    path.write_text("event_id,start,end\n1,2009-07-03,2009-07-03\n", encoding="utf-8")
    stamp_before = _stamp(path)
    load_anomaly_events(str(path))
    load_anomaly_events(str(path))
    assert _stamp(path) == stamp_before, "reading must not touch the file"


def test_every_file_backed_loader_takes_an_mtime(tmp_path) -> None:
    """Guards against someone adding a cached reader keyed only on a path."""
    pytest.importorskip("streamlit")
    import inspect

    from app import state

    cached = [
        name
        for name in dir(state)
        if name.startswith("_read_") and callable(getattr(state, name))
    ]
    assert cached, "expected the private cached readers to exist"
    for name in cached:
        func = getattr(state, name)
        target = getattr(func, "__wrapped__", func)
        params = inspect.signature(target).parameters
        assert "mtime" in params, f"{name} is keyed without an mtime"


# ==========================================================================
# Jumping to an event, at a speed that can actually show one
# ==========================================================================
#
# The regression this locks down: the sidebar assigns the Speed slider onto
# the drilling engine on every rerun, and the panel renders after the sidebar.
# So ``engine.speed = 10.0`` inside the jump handler was undone by the very
# rerun it triggered, and playback resumed at 1 hour/sec - 360 bins a second.
# Jumping to a 40-second event left the clock eight simulated hours past it
# with the banner showing green.

#: The drilling log is resampled to 10-second bins.
DRILLING_BIN_SECONDS = 10.0
#: The shortest event in the persisted run spans 3 bins.
SHORTEST_EVENT_BINS = 3
#: Default of main.py's "Seconds per refresh" slider, asserted below.
DEFAULT_REFRESH_SECONDS = 1.0


def test_review_speed_is_the_slowest_preset() -> None:
    pytest.importorskip("streamlit")
    from app.state import REVIEW_SPEED, REVIEW_SPEED_LABEL, SPEED_PRESETS

    assert SPEED_PRESETS[REVIEW_SPEED_LABEL] == REVIEW_SPEED
    assert min(SPEED_PRESETS.values()) == REVIEW_SPEED
    # select_slider orders by insertion, so the slowest has to come first.
    assert next(iter(SPEED_PRESETS)) == REVIEW_SPEED_LABEL


def test_the_refresh_default_is_what_the_review_speed_assumes() -> None:
    source = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    assert '"Seconds per refresh", 0.5, 5.0, 1.0' in source, (
        "the review speed is sized against a 1.0 s refresh; if that default "
        "moves, re-derive it"
    )


def test_review_speed_cannot_stride_over_the_shortest_event() -> None:
    """One refresh must land inside a 3-bin event, not across it."""
    pytest.importorskip("streamlit")
    from app.state import REVIEW_SPEED

    stride = REVIEW_SPEED * DEFAULT_REFRESH_SECONDS / DRILLING_BIN_SECONDS
    assert stride <= SHORTEST_EVENT_BINS, (
        f"a refresh covers {stride:.0f} bins; the shortest event is "
        f"{SHORTEST_EVENT_BINS}"
    )


def test_every_other_preset_would_step_over_an_event() -> None:
    """Why a new preset was needed rather than reusing the slowest one."""
    pytest.importorskip("streamlit")
    from app.state import REVIEW_SPEED_LABEL, SPEED_PRESETS

    for label, speed in SPEED_PRESETS.items():
        if label == REVIEW_SPEED_LABEL:
            continue
        stride = speed * DEFAULT_REFRESH_SECONDS / DRILLING_BIN_SECONDS
        assert stride > SHORTEST_EVENT_BINS, f"{label} would not have needed it"


def test_the_jump_asks_the_sidebar_for_the_speed() -> None:
    """Assigning engine.speed from the panel is undone by the next rerun."""
    source = (ROOT / "app" / "panels.py").read_text(encoding="utf-8")
    assert '"_drill_speed_request"' in source
    assert "REVIEW_SPEED_LABEL" in source


def test_the_speed_request_is_applied_before_the_widget_exists() -> None:
    """Streamlit raises if a widget's key is written after instantiation."""
    source = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    assert source.index("_drill_speed_request") < source.index('key="drill_speed"')




def test_the_banner_names_a_combined_score_only_flag_as_the_events_table_does() -> None:
    """A bin can be flagged with no detector over its own threshold.

    Observed live at 2009-07-03 18:42:10: combined score 0.506, every
    ``*_flag`` false. The banner called that "detectors: none", which reads as
    a broken join rather than the weaker-lead distinction it is - the exact
    wording ``combine.py`` already avoided for the events table.
    """
    pytest.importorskip("streamlit")
    from src.anomaly import COMBINED_ONLY_LABEL

    source = (ROOT / "app" / "panels.py").read_text(encoding="utf-8")
    assert "COMBINED_ONLY_LABEL" in source
    assert "or 'none'" not in source
    assert COMBINED_ONLY_LABEL == "combined-score only"


# ==========================================================================
# The lead-in is phased against the stride, not a fixed number of bins
# ==========================================================================
#
# After a seek the replay renders bins S+stride, S+2*stride, ... and nothing
# between them, so an event at S+lead is displayed only when lead is a whole
# multiple of stride. Phase decides whether the banner is ever seen; distance
# does not. A fixed lead of 6 hid this, because at the default one-second
# refresh the stride is one bin and every bin renders.

#: What main.py's "Seconds per refresh" slider offers: 0.5 to 5.0, step 0.5.
REFRESH_INTERVALS = [0.5 * n for n in range(1, 11)]


def _bin_source(start: str = "2009-07-07 21:00:00", n_bins: int = 400):
    """A drilling-shaped source: one entity, uniform 10-second bins."""
    from src.streaming.sources import FrameSource

    index = pd.date_range(start, periods=n_bins, freq="10s")
    frame = pd.DataFrame(
        {
            "timestamp": index,
            "NPD_WELL_BORE_NAME": "15/9-F-9 A",
            "rop": 1.0,
        }
    )
    return FrameSource(frame, time_column="timestamp")


def _rendered_bins(event_start, lead: int, speed: float, interval: float, frames: int = 12):
    """Bins the panel would actually display, one per refresh.

    Drives the real engine rather than a model of it: the panel renders
    ``buffer.latest()``, which is the last tick of each ``advance_seconds``
    batch.
    """
    from src.streaming.clock import FakeClock
    from src.streaming.engine import ReplayEngine

    source = _bin_source()
    engine = ReplayEngine(source, clock=FakeClock(), max_wait_seconds=0.0)
    engine.start()
    engine.seek(event_start - pd.Timedelta(seconds=lead * 10))
    engine.start()

    shown = []
    for _ in range(frames):
        batch = engine.advance_seconds(speed * interval, max_ticks=20_000)
        if not batch:
            break
        shown.append(batch[-1].timestamp)
    return shown


@pytest.mark.parametrize("interval", REFRESH_INTERVALS)
def test_the_lead_is_a_whole_number_of_strides(interval: float) -> None:
    pytest.importorskip("streamlit")
    from app.state import REVIEW_SPEED, event_lead_bins, replay_stride_bins

    stride = replay_stride_bins(REVIEW_SPEED, interval)
    lead = event_lead_bins(REVIEW_SPEED, interval)
    assert lead % stride == 0, f"lead {lead} is not a multiple of stride {stride}"
    assert lead >= stride, "the event must be at least one refresh away"


@pytest.mark.parametrize("interval", REFRESH_INTERVALS)
def test_a_refresh_lands_on_the_event_at_every_interval(interval: float) -> None:
    """The property that matters: the first flagged bin is rendered."""
    pytest.importorskip("streamlit")
    from app.state import REVIEW_SPEED, event_lead_bins

    event_start = pd.Timestamp("2009-07-07 21:37:40")
    lead = event_lead_bins(REVIEW_SPEED, interval)
    shown = _rendered_bins(event_start, lead, REVIEW_SPEED, interval)
    assert event_start in shown, (
        f"at {interval}s per refresh the replay renders {shown[:4]}..., "
        f"stepping over the event at {event_start}"
    )


def test_a_fixed_lead_steps_over_the_event_at_a_slow_refresh() -> None:
    """The bug this replaces, pinned so it cannot come back quietly.

    Six bins of lead against a five-bin stride lands one bin short, and the
    next frame is four bins past the end of a three-bin event.
    """
    pytest.importorskip("streamlit")
    from app.state import REVIEW_SPEED

    event_start = pd.Timestamp("2009-07-07 21:37:40")
    event = {event_start + pd.Timedelta(seconds=10 * i) for i in range(3)}
    shown = _rendered_bins(event_start, 6, REVIEW_SPEED, 5.0)
    assert not event & set(shown), "the old fixed lead should have missed it"


@pytest.mark.parametrize("interval", REFRESH_INTERVALS)
def test_the_lead_is_never_below_the_minimum(interval: float) -> None:
    pytest.importorskip("streamlit")
    from app.state import MIN_EVENT_LEAD_BINS, REVIEW_SPEED, event_lead_bins

    assert event_lead_bins(REVIEW_SPEED, interval) >= MIN_EVENT_LEAD_BINS


@pytest.mark.parametrize("interval", REFRESH_INTERVALS)
def test_the_wait_before_the_banner_stays_watchable(interval: float) -> None:
    """Run-up is also dead time, so it must not grow with the interval."""
    pytest.importorskip("streamlit")
    from app.state import REVIEW_SPEED, event_lead_bins, replay_stride_bins

    refreshes = event_lead_bins(REVIEW_SPEED, interval) / replay_stride_bins(
        REVIEW_SPEED, interval
    )
    assert refreshes * interval <= 12.0, f"{refreshes * interval:.1f}s of green first"


def test_stride_is_a_ceiling_never_zero() -> None:
    """advance_seconds stops at the first bin at or past the span, and always
    emits at least one tick, so half a bin is still a whole bin."""
    pytest.importorskip("streamlit")
    from app.state import replay_stride_bins

    assert replay_stride_bins(10.0, 0.5) == 1  # half a bin rounds up
    assert replay_stride_bins(10.0, 1.0) == 1
    assert replay_stride_bins(10.0, 2.5) == 3  # 25s spans into the third bin
    assert replay_stride_bins(10.0, 5.0) == 5
    assert replay_stride_bins(0.0, 5.0) == 1  # never zero


def test_the_bin_width_agrees_with_the_resample_rule() -> None:
    pytest.importorskip("streamlit")
    from app.state import DRILLING_BIN_RULE, DRILLING_BIN_SECONDS

    assert pd.Timedelta(DRILLING_BIN_RULE).total_seconds() == DRILLING_BIN_SECONDS
    source = (ROOT / "app" / "state.py").read_text(encoding="utf-8")
    assert 'load_drilling_grid(DRILLING_BIN_RULE' in source, (
        "the replay stride is counted in bins of this width; the resample must "
        "not hardcode a different one"
    )


def test_the_panel_gets_the_interval_from_the_sidebar() -> None:
    """The jump handler runs in the panel, which never sees ``options``."""
    source = (ROOT / "app" / "main.py").read_text(encoding="utf-8")
    assert "state.refresh_interval = interval" in source
    assert source.index("interval = st.sidebar.slider") < source.index(
        "state.refresh_interval = interval"
    )


# ==========================================================================
# Every persisted event is reachable at every refresh rate
# ==========================================================================
#
# The property above is about the first bin; this one is about the banner
# rendering at all, checked against the real events rather than a chosen one.
# It is also the correction to a first reading of this bug: a lead that does
# not divide the stride can still land on a *later* bin of a long enough
# event, so the fixed lead of 6 was fine up to 4.0s and failed only at 4.5s
# and slower - where it dropped six of the seven events.

EVENTS_CSV = Path("models/15_9-F-9_A/anomaly/events.csv")


def _event_bin_counts() -> list[int]:
    if not (ROOT / EVENTS_CSV).is_file():
        pytest.skip("no persisted anomaly run")
    return [int(n) for n in pd.read_csv(ROOT / EVENTS_CSV)["n_bins"]]


def _renders_a_flagged_bin(lead: int, stride: int, n_bins: int, horizon: int = 60) -> bool:
    """Frames sit at k*stride from the seek point; the event occupies
    ``[lead, lead + n_bins - 1]`` in those same units."""
    return any(0 <= k * stride - lead <= n_bins - 1 for k in range(1, horizon))


@pytest.mark.parametrize("interval", REFRESH_INTERVALS)
def test_every_event_renders_at_every_refresh_rate(interval: float) -> None:
    pytest.importorskip("streamlit")
    from app.state import REVIEW_SPEED, event_lead_bins, replay_stride_bins

    stride = replay_stride_bins(REVIEW_SPEED, interval)
    lead = event_lead_bins(REVIEW_SPEED, interval)
    missed = [n for n in _event_bin_counts() if not _renders_a_flagged_bin(lead, stride, n)]
    assert not missed, (
        f"at {interval}s per refresh (stride {stride}, lead {lead}) events of "
        f"{missed} bins are never rendered"
    )


def test_the_old_fixed_lead_dropped_most_events_at_the_slowest_refresh() -> None:
    """Pins the size of the bug, not just its existence."""
    pytest.importorskip("streamlit")
    from app.state import REVIEW_SPEED, replay_stride_bins

    counts = _event_bin_counts()
    stride = replay_stride_bins(REVIEW_SPEED, 5.0)
    shown = [n for n in counts if _renders_a_flagged_bin(6, stride, n)]
    assert len(shown) == 1, f"expected only the longest event to survive, got {shown}"
    assert max(counts) in shown, "the surviving event should be the longest one"


def test_the_readme_describes_the_review_speed_and_jump_control() -> None:
    """Prose has gone stale twice in this project; the dashboard section now
    documents behaviour that only exists in two small functions."""
    pytest.importorskip("streamlit")
    from app.state import REVIEW_SPEED_LABEL

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert REVIEW_SPEED_LABEL in text, "README must name the review-speed preset"
    assert "event_lead_bins" in text
    assert "combined-score only" in text
    # The claim the correction above fixed: the fixed lead failed at 4.5s and
    # slower, not at 3.5s.
    assert "3.5 seconds and slower" not in text


def test_every_readme_figure_exists() -> None:
    """A README image that 404s is invisible until someone opens the page.

    Cheap to check, and the dashboard figure is generated by a script that is
    easy to forget to re-run.
    """
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    referenced = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert referenced, "README should carry figures"
    missing = [ref for ref in referenced if not (ROOT / ref).is_file()]
    assert not missing, f"README references missing images: {missing}"


@pytest.mark.parametrize(
    "name", ["dashboard_field_overview.png", "dashboard_drilling_anomaly.png"]
)
def test_the_dashboard_figures_are_referenced_and_reproducible(name: str) -> None:
    """These are screenshots of live UI, so they go stale silently."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert (ROOT / "docs" / "images" / name).is_file()
    assert name in text
    assert "scripts/capture_dashboard.py" in text, (
        "a screenshot nobody can regenerate is a screenshot that rots"
    )
    assert (ROOT / "scripts" / "capture_dashboard.py").is_file()


def test_the_capture_script_can_produce_each_figure_alone() -> None:
    """Both figures share one browser session, but recapturing one should not
    force the other - the drilling resample costs 95 s and the field replay
    several minutes."""
    source = (ROOT / "scripts" / "capture_dashboard.py").read_text(encoding="utf-8")
    for figure in ("field", "drilling"):
        assert f'"{figure}"' in source
    assert "choices=" in source, "the figure selector should reject typos"


# ==========================================================================
# The panel reports the model the pipeline chose, not a hardcoded one
# ==========================================================================


def _manifest(best_one_step, **one_step):
    """A manifest shaped like the real ones, with only what the panel reads."""
    table = {
        "persistence": {"R2": 0.909, "MAE": 22.0, "RMSE": 30.0,
                        "skill_vs_persistence": 0.0},
    }
    table.update(one_step)
    return {
        "well_id": "15/9-F-test",
        "split_date": "2016-01-29",
        "best_one_step": best_one_step,
        "best_multi_step": None,
        "metrics": {"one_step": table, "multi_step": {}},
    }


def test_selected_model_returns_the_manifests_own_choice() -> None:
    """Not xgboost by assumption: 15/9-F-14's best one-step model is the LSTM,
    and reading a hardcoded key reported the wrong model's metrics."""
    pytest.importorskip("streamlit")
    from app.panels import selected_model

    manifest = _manifest(
        "lstm",
        lstm={"R2": 0.916, "MAE": 9.9, "skill_vs_persistence": 0.009},
        xgboost={"R2": -4.074, "MAE": 401.1, "skill_vs_persistence": -54.8},
    )
    best, metrics, baseline = selected_model(manifest, "one_step")

    assert best == "lstm"
    assert metrics["R2"] == pytest.approx(0.916)
    assert baseline["R2"] == pytest.approx(0.909)


def test_selected_model_reports_no_winner_rather_than_the_least_bad() -> None:
    """15/9-F-11: every challenger loses to persistence, so ``_best`` records
    None. The panel must not dig out a rejected model and print its R2."""
    pytest.importorskip("streamlit")
    from app.panels import selected_model

    manifest = _manifest(
        None,
        lstm={"R2": 0.882, "skill_vs_persistence": -0.303},
        xgboost={"R2": -4.074, "skill_vs_persistence": -54.824},
    )
    best, metrics, baseline = selected_model(manifest, "one_step")

    assert best is None
    assert metrics == {}, "a rejected model's metrics must not be surfaced"
    assert baseline["R2"] == pytest.approx(0.909)


def test_selected_model_handles_a_manifest_with_no_metrics() -> None:
    pytest.importorskip("streamlit")
    from app.panels import selected_model

    for manifest in ({}, {"metrics": {}}, {"metrics": {"one_step": {}}}):
        assert selected_model(manifest, "one_step") == (None, {}, {})


def test_selected_model_knows_each_regimes_baseline() -> None:
    """One-step is scored against persistence, multi-step against a flat
    line, and mixing them up silently reads a missing key."""
    pytest.importorskip("streamlit")
    from app.panels import BASELINES, selected_model

    assert BASELINES == {"one_step": "persistence", "multi_step": "last_value"}

    manifest = {
        "best_multi_step": "arima",
        "metrics": {
            "multi_step": {
                "arima": {"R2": 0.647, "skill_vs_last_value": 0.006},
                "last_value": {"R2": 0.6, "skill_vs_last_value": 0.0},
            }
        },
    }
    best, metrics, baseline = selected_model(manifest, "multi_step")
    assert best == "arima"
    assert metrics["skill_vs_last_value"] == pytest.approx(0.006)
    assert baseline["R2"] == pytest.approx(0.6)


def test_the_panel_no_longer_hardcodes_a_model_or_a_baseline_score() -> None:
    """The regression this replaces: a literal "xgboost" key and a literal
    persistence R2 in the tooltip, both shown on all five wells."""
    source = (ROOT / "app" / "panels.py").read_text(encoding="utf-8")
    assert '.get("xgboost"' not in source
    assert "0.880" not in source, "the baseline R2 belongs to one well only"
    assert "did not beat a\n            flat line" not in source
    assert "did not beat a " not in source


# ==========================================================================
# A forecast chart plots one model, not all five
# ==========================================================================


def _multi_model_predictions() -> pd.DataFrame:
    """Shaped like the real parquet: every candidate, five rows per date."""
    dates = pd.date_range("2016-01-29", periods=4, freq="D")
    rows = []
    for name, offset in (
        ("persistence", 0), ("arps", 17), ("prophet", 120),
        ("xgboost", 34), ("lstm", -9),
    ):
        for day, date in enumerate(dates):
            rows.append(
                {DATE: date, "model": name, "regime": "one_step",
                 "y_true": 1000 + day, "y_pred": 1000 + day + offset}
            )
    return pd.DataFrame(rows)


def test_forecast_chart_refuses_a_frame_holding_several_models() -> None:
    """The regression: 233 test days x 5 models went in as one series, so the
    "forecast" line sawtoothed between five models on every date while the
    legend named only XGBoost."""
    frame = _multi_model_predictions()
    assert frame.groupby(DATE).size().max() == 5

    with pytest.raises(ValueError, match="several models"):
        charts.forecast_chart(pd.DataFrame(), frame, "15/9-F-11")


def test_residual_chart_refuses_a_frame_holding_several_models() -> None:
    with pytest.raises(ValueError, match="several models"):
        charts.residual_chart(_multi_model_predictions())


def test_a_narrowed_frame_draws_one_clean_series() -> None:
    frame = _multi_model_predictions()
    one = frame[frame["model"] == "lstm"]

    figure = charts.forecast_chart(pd.DataFrame(), one, "15/9-F-11",
                                   model_label="lstm")

    traces = [t for t in figure.data if t.name and "forecast" in t.name]
    assert len(traces) == 1
    assert traces[0].name == "forecast (lstm, 1-step)"
    assert len(traces[0].y) == 4, "one point per date, not five"


def test_the_legend_names_the_model_it_was_given() -> None:
    """Not a hardcoded XGBoost: 15/9-F-14's best one-step model is the LSTM,
    and 15/9-F-11 has none at all."""
    frame = _multi_model_predictions()
    one = frame[frame["model"] == "persistence"]

    named = charts.forecast_chart(pd.DataFrame(), one, "W",
                                  model_label="persistence (baseline)")
    assert any("persistence (baseline)" in (t.name or "") for t in named.data)

    generic = charts.forecast_chart(pd.DataFrame(), one, "W")
    assert any(t.name == "forecast (1-step)" for t in generic.data)
    assert not any("XGBoost" in (t.name or "") for t in generic.data)


def test_charts_name_no_model_of_their_own() -> None:
    source = (ROOT / "app" / "charts.py").read_text(encoding="utf-8")
    for name in ("XGBoost", "xgboost", "Prophet", "LSTM"):
        assert f'"{name}' not in source, (
            f"{name} is hardcoded in a chart label; the model varies per well"
        )


# ==========================================================================
# packages.txt is an apt argument list, not a config file
# ==========================================================================


def test_packages_txt_holds_only_bare_package_names() -> None:
    """Community Cloud pipes every line to `apt-get install` through xargs,
    and there is no comment syntax. A commented header made apt try to
    install "#", "the" and "repository", and an apostrophe in the prose broke
    xargs quoting, failing the deploy before Python started."""
    path = ROOT / "packages.txt"
    if not path.is_file():
        pytest.skip("no packages.txt in this checkout")

    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines, "an empty packages.txt should be deleted, not shipped"

    for number, line in enumerate(lines, start=1):
        assert line.strip(), f"line {number} is blank"
        assert line == line.strip(), f"line {number} carries stray whitespace"
        assert not line.startswith("#"), (
            f"line {number} is a comment, and packages.txt takes none: {line!r}"
        )
        assert re.fullmatch(r"[a-z0-9][a-z0-9+._-]*", line), (
            f"line {number} is not a bare apt package name: {line!r}"
        )


def test_the_apt_list_is_explained_somewhere_that_allows_prose() -> None:
    """The rationale has to live in the README, since the file cannot hold
    it. Losing the reason is how the comment got written in the first place."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "packages.txt" in text
    assert "libgomp1" in text
