"""Replay simulator tests.

Two carry the weight.

**Ordering.** 99.4% of production dates carry more than one well, so the
guarantee is *non-decreasing with a deterministic tie-break*, not strictly
increasing. A test asserting strict increase would fail on correct behaviour,
so this asserts the real property: never goes backwards, ties are ordered by
entity id, and two runs agree exactly.

**Speed.** Asserted against a :class:`FakeClock` rather than a wall clock, so
the check is exact and instant instead of slow and flaky: total time the engine
*asked* to sleep must equal the simulated span divided by the speed.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.streaming.buffer import RollingBuffer
from src.streaming.clock import FakeClock, RealClock
from src.streaming.engine import (
    DAY_PER_SECOND,
    HOUR_PER_SECOND,
    EngineState,
    ReplayEngine,
)
from src.streaming.publishers import (
    BufferPublisher,
    CallbackPublisher,
    CompositePublisher,
    NullPublisher,
    TickPublisher,
    TwinPublisher,
)
from src.streaming.sources import FrameSource
from src.streaming.tick import DATE_COLUMN, WELL_COLUMN, Tick
from src.twin.asset import Asset
from src.twin.state import WellMetadata
from src.twin.well import Well

WELLS = ("SYN-A", "SYN-B", "SYN-C")


def make_frame(days: int = 10, wells: tuple[str, ...] = WELLS) -> pd.DataFrame:
    """Daily records for several wells, deliberately shuffled.

    Shuffled so a test can tell whether the source really sorts, rather than
    inheriting an order the fixture handed it.
    """
    rows = []
    for day in range(days):
        stamp = pd.Timestamp("2014-01-01") + pd.Timedelta(days=day)
        for index, well in enumerate(wells):
            rows.append(
                {
                    DATE_COLUMN: stamp,
                    WELL_COLUMN: well,
                    "BORE_OIL_VOL": 100.0 + index * 10 + day,
                    "BORE_GAS_VOL": 15_000.0,
                    "BORE_WAT_VOL": 50.0,
                    "ON_STREAM_HRS": 24.0,
                }
            )
    frame = pd.DataFrame(rows)
    return frame.sample(frac=1.0, random_state=1).reset_index(drop=True)


@pytest.fixture
def source() -> FrameSource:
    return FrameSource(make_frame())


# ==========================================================================
# Ordering
# ==========================================================================


def test_ticks_are_emitted_in_non_decreasing_time_order(source: FrameSource) -> None:
    """The headline guarantee, stated as it actually holds."""
    timestamps = [tick.timestamp for tick in source]
    assert timestamps == sorted(timestamps)
    assert len(timestamps) == 30
    for earlier, later in zip(timestamps, timestamps[1:], strict=False):
        assert earlier <= later, "replay went backwards in time"


def test_ties_are_broken_by_entity_id(source: FrameSource) -> None:
    """Three wells share every date; their order must be fixed, not incidental."""
    by_date: dict[pd.Timestamp, list[str]] = {}
    for tick in source:
        by_date.setdefault(tick.timestamp, []).append(tick.entity_id)
    assert by_date, "expected ticks"
    for entities in by_date.values():
        assert entities == sorted(entities)
        assert entities == list(WELLS)


def test_two_runs_are_identical(source: FrameSource) -> None:
    first = [(t.timestamp, t.entity_id) for t in source]
    source.reset()
    second = [(t.timestamp, t.entity_id) for t in source]
    assert first == second


def test_source_sorts_a_shuffled_frame() -> None:
    """The fixture is shuffled; the source must not depend on input order."""
    a = FrameSource(make_frame().sample(frac=1.0, random_state=7))
    b = FrameSource(make_frame().sample(frac=1.0, random_state=99))
    assert [(t.timestamp, t.entity_id) for t in a] == [
        (t.timestamp, t.entity_id) for t in b
    ]


def test_source_drops_unparseable_timestamps() -> None:
    frame = make_frame(days=3)
    frame.loc[0, DATE_COLUMN] = pd.NaT
    source = FrameSource(frame)
    assert source.n_dropped == 1
    assert len(source) == 8


def test_source_requires_its_columns() -> None:
    with pytest.raises(KeyError, match="time column"):
        FrameSource(pd.DataFrame({"x": [1]}), time_column="nope")


def test_engine_preserves_source_order(source: FrameSource) -> None:
    engine = ReplayEngine(source, speed=DAY_PER_SECOND, clock=FakeClock())
    ticks = list(engine.stream())
    stamps = [tick.timestamp for tick in ticks]
    assert stamps == sorted(stamps)
    assert [tick.sequence for tick in ticks] == list(range(len(ticks)))


# ==========================================================================
# Speed
# ==========================================================================


def test_speed_setting_is_respected(source: FrameSource) -> None:
    """Total requested sleep equals simulated span divided by speed."""
    clock = FakeClock()
    engine = ReplayEngine(
        source, speed=DAY_PER_SECOND, clock=clock, max_wait_seconds=None
    )
    engine.run()

    span = source.span_seconds  # 9 days between first and last tick
    assert span == pytest.approx(9 * 86_400.0)
    assert clock.total_slept == pytest.approx(span / DAY_PER_SECOND)
    assert clock.total_slept == pytest.approx(9.0), "9 days at 1 day/s = 9 s"


def test_doubling_the_speed_halves_the_wait() -> None:
    def total_at(speed: float) -> float:
        clock = FakeClock()
        ReplayEngine(
            FrameSource(make_frame()), speed=speed, clock=clock, max_wait_seconds=None
        ).run()
        return clock.total_slept

    slow = total_at(DAY_PER_SECOND)
    fast = total_at(DAY_PER_SECOND * 2)
    assert fast == pytest.approx(slow / 2)


def test_hour_per_second_matches_the_stated_ratio() -> None:
    """One hour of history per real second: a 10-day replay takes 240 s."""
    clock = FakeClock()
    ReplayEngine(
        FrameSource(make_frame()),
        speed=HOUR_PER_SECOND,
        clock=clock,
        max_wait_seconds=None,
    ).run()
    assert clock.total_slept == pytest.approx(9 * 24.0)


def test_tied_timestamps_wait_zero(source: FrameSource) -> None:
    """A day's three wells arrive together, as they did in reality."""
    clock = FakeClock()
    ReplayEngine(source, speed=DAY_PER_SECOND, clock=clock, max_wait_seconds=None).run()
    zero_waits = sum(1 for wait in clock.slept if wait == 0.0)
    # 30 ticks: 1 first tick + 2 tied per day x 10 days = 21 zero waits.
    assert zero_waits == 21
    assert sum(1 for wait in clock.slept if wait > 0) == 9


def test_large_gaps_are_capped() -> None:
    """The real record has 99 calendar gaps, the largest 29 days."""
    frame = pd.DataFrame(
        {
            DATE_COLUMN: [pd.Timestamp("2014-01-01"), pd.Timestamp("2014-01-30")],
            WELL_COLUMN: ["SYN-A", "SYN-A"],
            "BORE_OIL_VOL": [100.0, 90.0],
        }
    )
    clock = FakeClock()
    ReplayEngine(
        FrameSource(frame), speed=HOUR_PER_SECOND, clock=clock, max_wait_seconds=2.0
    ).run()
    # Uncapped this is 29 days / 3600 = 696 s; the cap holds it to 2 s.
    assert clock.total_slept == pytest.approx(2.0)


def test_uncapped_gap_is_proportional() -> None:
    frame = pd.DataFrame(
        {
            DATE_COLUMN: [pd.Timestamp("2014-01-01"), pd.Timestamp("2014-01-30")],
            WELL_COLUMN: ["SYN-A", "SYN-A"],
            "BORE_OIL_VOL": [100.0, 90.0],
        }
    )
    clock = FakeClock()
    ReplayEngine(
        FrameSource(frame), speed=HOUR_PER_SECOND, clock=clock, max_wait_seconds=None
    ).run()
    assert clock.total_slept == pytest.approx(29 * 86_400 / 3600)


@pytest.mark.parametrize("bad", [0.0, -1.0])
def test_non_positive_speed_rejected(source: FrameSource, bad: float) -> None:
    with pytest.raises(ValueError, match="speed must be positive"):
        ReplayEngine(source, speed=bad)


def test_real_clock_does_not_sleep_on_zero() -> None:
    RealClock().sleep(0.0)
    RealClock().sleep(-1.0)


# ==========================================================================
# Controls
# ==========================================================================


def test_pause_stops_emission_and_resume_continues(source: FrameSource) -> None:
    engine = ReplayEngine(source, clock=FakeClock()).start()
    first = engine.advance(5)
    assert len(first) == 5

    engine.pause()
    assert engine.state is EngineState.PAUSED
    assert engine.advance(5) == [], "paused engine must emit nothing"
    assert engine.sequence == 5, "position must not move while paused"

    engine.resume()
    second = engine.advance(5)
    assert len(second) == 5
    assert second[0].sequence == 5, "resume continues, it does not restart"


def test_reset_rewinds_to_the_beginning(source: FrameSource) -> None:
    engine = ReplayEngine(source, clock=FakeClock()).start()
    engine.advance(10)
    assert engine.sequence == 10

    engine.reset()
    assert engine.state is EngineState.IDLE
    assert engine.sequence == 0
    assert engine.simulated_time is None

    engine.start()
    again = engine.advance(1)
    assert again[0].timestamp == pd.Timestamp("2014-01-01")


def test_engine_finishes_and_reports_state(source: FrameSource) -> None:
    engine = ReplayEngine(source, clock=FakeClock())
    assert engine.run() == 30
    assert engine.state is EngineState.FINISHED
    assert engine.advance(1) == []
    assert engine.progress == pytest.approx(1.0)


def test_advance_before_start_emits_nothing(source: FrameSource) -> None:
    engine = ReplayEngine(source, clock=FakeClock())
    assert engine.state is EngineState.IDLE
    assert engine.advance(3) == []


def test_stop_closes_the_publisher(source: FrameSource) -> None:
    class Closeable:
        closed = False

        def publish(self, tick: Tick) -> None: ...

        def close(self) -> None:
            self.closed = True

    publisher = Closeable()
    engine = ReplayEngine(source, clock=FakeClock(), publisher=publisher).start()
    engine.advance(2)
    engine.stop()
    assert publisher.closed
    assert engine.advance(1) == []


def test_run_honours_max_ticks(source: FrameSource) -> None:
    engine = ReplayEngine(source, clock=FakeClock())
    assert engine.run(max_ticks=4) == 4
    assert engine.sequence == 4


def test_progress_tracks_position(source: FrameSource) -> None:
    engine = ReplayEngine(source, clock=FakeClock()).start()
    engine.advance(15)
    assert engine.progress == pytest.approx(0.5)


# ==========================================================================
# Publishers: the seam a message bus slots into
# ==========================================================================


class RecordingPublisher:
    """Stands in for MQTT or Redis: same two methods, nothing else."""

    def __init__(self) -> None:
        self.received: list[Tick] = []
        self.closed = False

    def publish(self, tick: Tick) -> None:
        self.received.append(tick)

    def close(self) -> None:
        self.closed = True


def test_engine_depends_only_on_the_publisher_protocol(source: FrameSource) -> None:
    """A transport it has never heard of must work without engine changes."""
    publisher = RecordingPublisher()
    assert isinstance(publisher, TickPublisher)

    engine = ReplayEngine(source, clock=FakeClock(), publisher=publisher)
    engine.run()
    assert len(publisher.received) == 30
    assert [t.sequence for t in publisher.received] == list(range(30))


def test_buffer_publisher_fills_the_buffer(source: FrameSource) -> None:
    buffer = RollingBuffer(maxlen=100)
    ReplayEngine(
        source, clock=FakeClock(), publisher=BufferPublisher(buffer)
    ).run()
    assert len(buffer) == 30
    assert buffer.latest().entity_id in WELLS


def test_buffer_respects_maxlen(source: FrameSource) -> None:
    buffer = RollingBuffer(maxlen=8)
    ReplayEngine(source, clock=FakeClock(), publisher=BufferPublisher(buffer)).run()
    assert len(buffer) == 8, "buffer must stay bounded"
    # Every well stays reachable even after ageing out of the window.
    assert set(buffer.entities) == set(WELLS)
    for well in WELLS:
        assert buffer.latest(well) is not None


def test_buffer_rejects_zero_maxlen() -> None:
    with pytest.raises(ValueError, match="maxlen"):
        RollingBuffer(maxlen=0)


def test_buffer_frame_shapes(source: FrameSource) -> None:
    buffer = RollingBuffer()
    ReplayEngine(source, clock=FakeClock(), publisher=BufferPublisher(buffer)).run()
    assert len(buffer.frame()) == 30
    assert len(buffer.frame(entity_id="SYN-A")) == 10
    assert len(buffer.latest_frame()) == 3


def test_composite_fans_out(source: FrameSource) -> None:
    a, b = RecordingPublisher(), RecordingPublisher()
    buffer = RollingBuffer()
    composite = CompositePublisher([a, b, BufferPublisher(buffer), NullPublisher()])
    ReplayEngine(source, clock=FakeClock(), publisher=composite).run()
    assert len(a.received) == len(b.received) == len(buffer) == 30
    composite.close()
    assert a.closed and b.closed


def test_callback_publisher_invokes_subscribers(source: FrameSource) -> None:
    seen: list[str] = []
    publisher = CallbackPublisher(lambda tick: seen.append(tick.entity_id))
    ReplayEngine(source, clock=FakeClock(), publisher=publisher).run()
    assert len(seen) == 30


# ==========================================================================
# Feeding the twin
# ==========================================================================


def _asset() -> Asset:
    return Asset(
        "SYN", [Well(WellMetadata(well_id=well, well_types="OP")) for well in WELLS]
    )


def test_twin_publisher_advances_well_state(source: FrameSource) -> None:
    asset = _asset()
    publisher = TwinPublisher(asset)
    ReplayEngine(source, clock=FakeClock(), publisher=publisher).run()

    assert publisher.n_applied == 30
    assert publisher.n_skipped == 0
    for well in asset.wells.values():
        assert well.state.timestamp == pd.Timestamp("2014-01-10")
        assert well.uptime() == pytest.approx(1.0)


def test_twin_publisher_skips_unknown_wells(source: FrameSource) -> None:
    """A field-wide replay into a twin built for one well should not die."""
    asset = Asset("SYN", [Well(WellMetadata(well_id="SYN-A", well_types="OP"))])
    publisher = TwinPublisher(asset)
    ReplayEngine(source, clock=FakeClock(), publisher=publisher).run()
    assert publisher.n_applied == 10
    assert publisher.n_skipped == 20


def test_twin_publisher_strict_mode_raises(source: FrameSource) -> None:
    asset = Asset("SYN", [Well(WellMetadata(well_id="SYN-A", well_types="OP"))])
    engine = ReplayEngine(
        source, clock=FakeClock(), publisher=TwinPublisher(asset, strict=True)
    )
    with pytest.raises(KeyError, match="unknown well"):
        engine.run()


def test_replay_drives_health(source: FrameSource) -> None:
    """End to end: ticks in, health index out."""
    asset = _asset()
    buffer = RollingBuffer()
    engine = ReplayEngine(
        source,
        clock=FakeClock(),
        publisher=CompositePublisher([TwinPublisher(asset), BufferPublisher(buffer)]),
    )
    engine.run()

    health = asset.health()
    assert 0.0 <= health.index <= 100.0
    assert len(buffer) == 30
    snapshot = asset.snapshot()
    assert len(snapshot) == 3
    assert snapshot["health_index"].notna().all()


def test_tick_renders_a_record_the_twin_accepts() -> None:
    tick = Tick(
        sequence=0,
        timestamp=pd.Timestamp("2014-01-01"),
        entity_id="SYN-A",
        payload={"BORE_OIL_VOL": 120.0, "ON_STREAM_HRS": 24.0},
    )
    record = tick.as_record()
    assert record[WELL_COLUMN] == "SYN-A"
    assert record[DATE_COLUMN] == pd.Timestamp("2014-01-01")

    well = Well(WellMetadata(well_id="SYN-A"))
    well.update(record)
    assert well.state.oil == 120.0


# ==========================================================================
# Seeking, and speed that actually means something
# ==========================================================================


def test_source_seeks_to_the_first_tick_at_or_after(source: FrameSource) -> None:
    position = source.seek(pd.Timestamp("2014-01-05"))
    assert position == 12, "3 wells x 4 earlier days"
    first = next(iter(source))
    assert first.timestamp == pd.Timestamp("2014-01-05")


def test_seek_before_the_start_lands_on_the_first_tick(source: FrameSource) -> None:
    assert source.seek(pd.Timestamp("2000-01-01")) == 0
    assert next(iter(source)).timestamp == pd.Timestamp("2014-01-01")


def test_seek_past_the_end_exhausts_the_source(source: FrameSource) -> None:
    assert source.seek(pd.Timestamp("2099-01-01")) == len(source)
    assert list(source) == []


def test_seek_is_idempotent(source: FrameSource) -> None:
    a = source.seek(pd.Timestamp("2014-01-07"))
    b = source.seek(pd.Timestamp("2014-01-07"))
    assert a == b


def test_engine_seek_skips_without_publishing(source: FrameSource) -> None:
    """Seeking is navigation, not replay: a jump must not force thousands of
    skipped records through the twin and the dashboard buffer."""
    publisher = RecordingPublisher()
    engine = ReplayEngine(source, clock=FakeClock(), publisher=publisher).start()

    engine.seek(pd.Timestamp("2014-01-08"))
    assert publisher.received == [], "seeking published something"

    emitted = engine.resume().advance(3)
    assert [t.timestamp for t in emitted] == [pd.Timestamp("2014-01-08")] * 3
    assert len(publisher.received) == 3


def test_engine_seek_clears_the_pacing_anchor(source: FrameSource) -> None:
    """The first tick after a jump must not be paced against the timestamp we
    jumped away from, which would be a huge spurious wait."""
    clock = FakeClock()
    engine = ReplayEngine(
        source, speed=DAY_PER_SECOND, clock=clock, max_wait_seconds=None
    ).start()
    engine.advance(3)
    slept_before = clock.total_slept

    engine.seek(pd.Timestamp("2014-01-09"))
    engine.resume().advance(1)
    assert clock.total_slept == pytest.approx(slept_before), (
        "the tick after a seek should wait zero, not for the skipped span"
    )


def test_seek_on_a_source_that_cannot_do_it_raises() -> None:
    class Unseekable:
        def __iter__(self):
            return iter(())

        def reset(self) -> None: ...

        def __len__(self) -> int:
            return 0

    engine = ReplayEngine(Unseekable(), clock=FakeClock())
    with pytest.raises(NotImplementedError, match="cannot seek"):
        engine.seek(pd.Timestamp("2014-01-01"))


def test_advance_seconds_covers_the_requested_span(source: FrameSource) -> None:
    """Speed means simulated seconds per real second, so one refresh must
    cover that much history however densely the stream is sampled."""
    engine = ReplayEngine(source, clock=FakeClock()).start()
    emitted = engine.advance_seconds(3 * 86_400.0)

    span = (emitted[-1].timestamp - emitted[0].timestamp).total_seconds()
    assert span >= 3 * 86_400.0

    # 10, not 12: three whole days (9 ticks) plus the first tick of day four,
    # which is the one that satisfies the span and ends the call. A timestamp
    # can therefore straddle two refreshes - the remaining wells arrive on the
    # next one. Harmless for a 1 s refresh, and the alternative needs lookahead
    # the iterator does not have.
    assert len(emitted) == 10
    assert emitted[-1].timestamp == pd.Timestamp("2014-01-04")


def test_advance_seconds_never_skips_a_timestamp(source: FrameSource) -> None:
    """Straddling a refresh is fine; losing a tick is not."""
    engine = ReplayEngine(source, clock=FakeClock()).start()
    collected = []
    while True:
        batch = engine.advance_seconds(2 * 86_400.0)
        if not batch:
            break
        collected.extend(batch)
    assert len(collected) == 30, "every tick must arrive exactly once"
    assert [t.sequence for t in collected] == list(range(30))


def test_advance_seconds_respects_the_safety_cap(source: FrameSource) -> None:
    engine = ReplayEngine(source, clock=FakeClock()).start()
    emitted = engine.advance_seconds(10 * 86_400.0, max_ticks=5)
    assert len(emitted) == 5, "one refresh must not be able to lock the UI"


def test_advance_seconds_is_inert_when_paused(source: FrameSource) -> None:
    engine = ReplayEngine(source, clock=FakeClock()).start()
    engine.pause()
    assert engine.advance_seconds(86_400.0) == []


def test_advance_seconds_stops_at_the_end(source: FrameSource) -> None:
    engine = ReplayEngine(source, clock=FakeClock()).start()
    emitted = engine.advance_seconds(10_000 * 86_400.0)
    assert len(emitted) == 30, "the whole source, then stop"
    assert engine.state is EngineState.FINISHED


def test_a_short_event_is_not_stepped_over_at_a_slow_speed(
    source: FrameSource,
) -> None:
    """The bug behind the unreachable banner: a stride wider than the event
    skips it. One day per refresh lands on every single day."""
    engine = ReplayEngine(source, clock=FakeClock()).start()
    seen = []
    for _ in range(10):
        batch = engine.advance_seconds(86_400.0)
        if not batch:
            break
        seen.extend(t.timestamp.normalize() for t in batch)
    assert pd.Timestamp("2014-01-05") in seen, "a single day was stepped over"
