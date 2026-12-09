"""The replay engine: walk history at a chosen speed, emit one tick at a time.

Caller-driven by design. The engine owns no thread; it holds playback state and
the caller pulls, which is exactly what a Streamlit dashboard wants: each
rerun calls ``advance(n)`` and paints what came back. A background thread would
have to be defended against Streamlit's habit of re-executing the script from
the top.

**Pacing.** Between consecutive ticks the engine waits
``simulated_gap / speed``, capped at ``max_wait_seconds``. The cap matters on
real data: the production record has 99 calendar gaps, the largest 29 days, and
uncapped at 1 hour/second that single hole would freeze a dashboard for 11.6
real minutes. Same-timestamp ticks wait zero, so a day's five wells arrive
together, which is what actually happened.

**Speed** is simulated seconds per real second. At ``DAY_PER_SECOND`` one day
of history passes every real second.
"""

from __future__ import annotations

from collections.abc import Iterator
from enum import StrEnum

import pandas as pd

from src.streaming.clock import Clock, RealClock
from src.streaming.publishers import CompositePublisher, TickPublisher
from src.streaming.sources import TickSource
from src.streaming.tick import Tick

#: Simulated seconds per real second.
HOUR_PER_SECOND = 3_600.0
DAY_PER_SECOND = 86_400.0
WEEK_PER_SECOND = 604_800.0
MONTH_PER_SECOND = 2_592_000.0

DEFAULT_MAX_WAIT = 2.0


class EngineState(StrEnum):
    """Where playback is."""

    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    FINISHED = "finished"
    STOPPED = "stopped"


class ReplayEngine:
    """Replays a :class:`~src.streaming.sources.TickSource` at a set speed."""

    def __init__(
        self,
        source: TickSource,
        *,
        speed: float = DAY_PER_SECOND,
        clock: Clock | None = None,
        publisher: TickPublisher | None = None,
        max_wait_seconds: float | None = DEFAULT_MAX_WAIT,
    ) -> None:
        if speed <= 0:
            raise ValueError(f"speed must be positive, got {speed}")
        if max_wait_seconds is not None and max_wait_seconds < 0:
            raise ValueError(
                f"max_wait_seconds must be non-negative or None, got {max_wait_seconds}"
            )

        self.source = source
        self.speed = float(speed)
        self.clock = clock if clock is not None else RealClock()
        self.publisher = publisher if publisher is not None else CompositePublisher()
        self.max_wait_seconds = max_wait_seconds

        self.state = EngineState.IDLE
        self._iterator: Iterator[Tick] | None = None
        self._sequence = 0
        self._last_timestamp: pd.Timestamp | None = None
        self._current: Tick | None = None

    # -- controls ----------------------------------------------------------

    def start(self) -> ReplayEngine:
        """Begin, or restart after a stop."""
        if self.state in (EngineState.FINISHED, EngineState.STOPPED):
            self.reset()
        if self._iterator is None:
            self._iterator = iter(self.source)
        self.state = EngineState.RUNNING
        return self

    def pause(self) -> ReplayEngine:
        """Hold position. ``advance`` returns nothing until resumed."""
        if self.state is EngineState.RUNNING:
            self.state = EngineState.PAUSED
        return self

    def resume(self) -> ReplayEngine:
        """Continue from where ``pause`` left off."""
        if self.state is EngineState.PAUSED:
            self.state = EngineState.RUNNING
        return self

    def stop(self) -> ReplayEngine:
        """End playback and release the publisher."""
        self.state = EngineState.STOPPED
        self.publisher.close()
        return self

    def reset(self) -> ReplayEngine:
        """Rewind to the first tick, back to IDLE."""
        self.source.reset()
        self._iterator = None
        self._sequence = 0
        self._last_timestamp = None
        self._current = None
        self.state = EngineState.IDLE
        return self

    def seek(self, timestamp: pd.Timestamp) -> int:
        """Move playback to the first tick at or after ``timestamp``.

        Nothing is published for the skipped ticks: seeking is navigation, not
        replay, so a consumer's buffer and the twin are left alone rather than
        being force-fed thousands of records nobody asked to see.

        Raises:
            NotImplementedError: If the source cannot position itself.
        """
        seek = getattr(self.source, "seek", None)
        if seek is None:
            raise NotImplementedError(
                f"{type(self.source).__name__} cannot seek; replay from reset() instead"
            )
        position = int(seek(timestamp))
        self._iterator = iter(self.source)
        self._sequence = position
        # Cleared so the first tick after a jump is not paced against the
        # timestamp we jumped away from.
        self._last_timestamp = None
        self._current = None
        if self.state in (EngineState.FINISHED, EngineState.STOPPED):
            self.state = EngineState.PAUSED
        return position

    def advance_seconds(
        self, simulated_seconds: float, *, max_ticks: int = 20_000
    ) -> list[Tick]:
        """Emit ticks until simulated time has moved on by ``simulated_seconds``.

        This is what a playback *speed* means when the engine cannot sleep:
        rather than pacing with a delay, the caller says how much history one
        refresh should cover and gets however many ticks that takes. A day of
        production is 5 ticks; a day of drilling is 8,640, and the caller
        should not have to know which.

        ``max_ticks`` bounds a single call so a large speed cannot lock up a
        UI thread on one refresh.
        """
        if simulated_seconds <= 0:
            return self.advance(1)
        if self.state is not EngineState.RUNNING:
            return []

        emitted: list[Tick] = []
        start = self._last_timestamp
        for _ in range(max_ticks):
            tick = self._emit()
            if tick is None:
                break
            emitted.append(tick)
            if start is None:
                start = tick.timestamp
                continue
            if (tick.timestamp - start).total_seconds() >= simulated_seconds:
                break
        return emitted

    # -- position ----------------------------------------------------------

    @property
    def sequence(self) -> int:
        """How many ticks have been emitted."""
        return self._sequence

    @property
    def current(self) -> Tick | None:
        return self._current

    @property
    def simulated_time(self) -> pd.Timestamp | None:
        """Where playback has reached in history."""
        return self._last_timestamp

    @property
    def is_running(self) -> bool:
        return self.state is EngineState.RUNNING

    @property
    def progress(self) -> float:
        """Fraction of the source consumed, 0.0 to 1.0."""
        try:
            total = len(self.source)
        except TypeError:
            return float("nan")
        return min(self._sequence / total, 1.0) if total else 1.0

    # -- playback ----------------------------------------------------------

    def _wait_for(self, timestamp: pd.Timestamp) -> float:
        """Real seconds to wait before emitting a tick at ``timestamp``."""
        if self._last_timestamp is None:
            return 0.0  # nothing precedes the first tick
        gap = (timestamp - self._last_timestamp).total_seconds()
        if gap <= 0:
            return 0.0  # tied timestamps: the day's wells arrive together
        wait = gap / self.speed
        if self.max_wait_seconds is not None:
            wait = min(wait, self.max_wait_seconds)
        return wait

    def _emit(self) -> Tick | None:
        """Pace, publish and account for one tick. None when exhausted."""
        if self._iterator is None:
            return None
        try:
            tick = next(self._iterator)
        except StopIteration:
            self.state = EngineState.FINISHED
            return None

        self.clock.sleep(self._wait_for(tick.timestamp))
        self.publisher.publish(tick)

        self._last_timestamp = tick.timestamp
        self._current = tick
        self._sequence += 1
        return tick

    def advance(self, n: int = 1) -> list[Tick]:
        """Emit up to ``n`` ticks. Empty while paused, stopped or finished.

        This is the primary API: a dashboard calls it once per rerun.
        """
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        if self.state is not EngineState.RUNNING:
            return []
        emitted: list[Tick] = []
        for _ in range(n):
            tick = self._emit()
            if tick is None:
                break
            emitted.append(tick)
        return emitted

    def stream(self) -> Iterator[Tick]:
        """Yield ticks while running; return on pause, stop or exhaustion."""
        if self.state is EngineState.IDLE:
            self.start()
        while self.state is EngineState.RUNNING:
            tick = self._emit()
            if tick is None:
                return
            yield tick

    def run(self, max_ticks: int | None = None) -> int:
        """Play to the end, or for ``max_ticks``. Returns the count emitted."""
        if self.state in (EngineState.IDLE, EngineState.FINISHED, EngineState.STOPPED):
            self.start()
        count = 0
        for _ in self.stream():
            count += 1
            if max_ticks is not None and count >= max_ticks:
                break
        return count

    def __iter__(self) -> Iterator[Tick]:
        return self.stream()

    def __repr__(self) -> str:
        return (
            f"<ReplayEngine {self.state.value} {self._sequence}/{len(self.source)} "
            f"@ {self.speed:,.0f}x, at {self.simulated_time}>"
        )
