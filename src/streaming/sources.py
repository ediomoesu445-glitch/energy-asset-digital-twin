"""Where ticks come from.

Ordering is settled here, once, and nowhere else. ``FrameSource`` sorts by
``(timestamp, entity_id)``, which matters more than it sounds: 99.4% of
production dates carry more than one well, so timestamps are overwhelmingly
tied. Sorting on time alone would leave the order of a day's five wells at the
mercy of whatever pandas did last, and two runs of the same replay would
disagree. With the entity id as tie-break the replay is identical every time.

"Chronological" here therefore means **non-decreasing**, not strictly
increasing. A test asserting strict increase would fail on correct behaviour.

The ``TickSource`` protocol is what lets a live feed replace history later
without the engine noticing.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Protocol, runtime_checkable

import pandas as pd

from src.config import Settings, load_settings
from src.streaming.tick import DATE_COLUMN, WELL_COLUMN, Tick


@runtime_checkable
class TickSource(Protocol):
    """A rewindable, ordered supply of ticks."""

    def __iter__(self) -> Iterator[Tick]: ...

    def reset(self) -> None:
        """Rewind to the first tick."""

    def seek(self, timestamp: pd.Timestamp) -> int:
        """Position at the first tick at or after ``timestamp``.

        Returns the new position. A source that cannot seek may raise
        NotImplementedError; the engine degrades to replaying from the start.
        """

    def __len__(self) -> int: ...


class FrameSource:
    """Replays any DataFrame carrying a timestamp column and an entity column."""

    def __init__(
        self,
        frame: pd.DataFrame,
        *,
        time_column: str = DATE_COLUMN,
        entity_column: str = WELL_COLUMN,
        drop_columns: tuple[str, ...] = (),
    ) -> None:
        if time_column not in frame.columns:
            raise KeyError(f"source frame has no time column {time_column!r}")
        if entity_column not in frame.columns:
            raise KeyError(f"source frame has no entity column {entity_column!r}")

        ordered = frame.copy()
        ordered[time_column] = pd.to_datetime(ordered[time_column], errors="coerce")
        before = len(ordered)
        ordered = ordered.dropna(subset=[time_column])
        self.n_dropped = before - len(ordered)

        # The tie-break that makes a replay reproducible.
        self._frame = ordered.sort_values(
            [time_column, entity_column], kind="mergesort"
        ).reset_index(drop=True)
        self.time_column = time_column
        self.entity_column = entity_column
        self.drop_columns = drop_columns
        self._position = 0

    def __len__(self) -> int:
        return len(self._frame)

    def reset(self) -> None:
        self._position = 0

    def seek(self, timestamp: pd.Timestamp) -> int:
        """Jump to the first tick at or after ``timestamp``.

        Ticks are already sorted, so this is a binary search rather than a
        scan - seeking into a 163,928-bin drilling log has to be instant if
        the dashboard is going to offer "jump to this event".
        """
        stamp = pd.Timestamp(timestamp)
        times = self._frame[self.time_column]
        if getattr(times.dt, "tz", None) is not None and stamp.tzinfo is None:
            stamp = stamp.tz_localize(times.dt.tz)
        elif getattr(times.dt, "tz", None) is None and stamp.tzinfo is not None:
            stamp = stamp.tz_localize(None)
        self._position = int(times.searchsorted(stamp, side="left"))
        return self._position

    @property
    def position(self) -> int:
        """Index of the next tick to be emitted."""
        return self._position

    @property
    def span_seconds(self) -> float:
        """Simulated seconds from first tick to last."""
        if len(self._frame) < 2:
            return 0.0
        times = self._frame[self.time_column]
        return float((times.iloc[-1] - times.iloc[0]).total_seconds())

    @property
    def first_timestamp(self) -> pd.Timestamp | None:
        if self._frame.empty:
            return None
        return self._frame[self.time_column].iloc[0]

    @property
    def last_timestamp(self) -> pd.Timestamp | None:
        if self._frame.empty:
            return None
        return self._frame[self.time_column].iloc[-1]

    def __iter__(self) -> Iterator[Tick]:
        skip = {self.time_column, self.entity_column, *self.drop_columns}
        columns = [c for c in self._frame.columns if c not in skip]
        for position in range(self._position, len(self._frame)):
            row = self._frame.iloc[position]
            yield Tick(
                sequence=position,
                timestamp=row[self.time_column],
                entity_id=str(row[self.entity_column]),
                payload={column: row[column] for column in columns},
            )
            self._position = position + 1

    def __repr__(self) -> str:
        return (
            f"<FrameSource {len(self)} ticks "
            f"{self.first_timestamp} -> {self.last_timestamp}>"
        )


def production_source(
    settings: Settings | None = None,
    *,
    wells: tuple[str, ...] | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> FrameSource:
    """Replay the daily production record, one row per well per day."""
    from src.ingestion.production import load_daily_production

    settings = settings or load_settings()
    daily = load_daily_production(settings)
    if wells is not None:
        daily = daily[daily[WELL_COLUMN].isin(wells)]
    if start is not None:
        daily = daily[daily[DATE_COLUMN] >= pd.Timestamp(start)]
    if end is not None:
        daily = daily[daily[DATE_COLUMN] <= pd.Timestamp(end)]
    return FrameSource(daily)


def drilling_source(
    settings: Settings | None = None,
    *,
    bin_size: str = "10s",
    well_id: str | None = None,
) -> FrameSource:
    """Replay the drilling log on a regular grid.

    The raw export interleaves logging systems across rows, so it is resampled
    before replay; otherwise most ticks would carry a handful of channels and
    nothing else.
    """
    from src.anomaly.features import build_features, load_drilling_frame
    from src.ingestion.warehouse import connect

    settings = settings or load_settings()
    con = connect(settings, read_only=True)
    try:
        raw = load_drilling_frame(con)
    finally:
        con.close()

    features = build_features(raw, bin_size=bin_size)
    frame = features.frame.reset_index().rename(columns={"time_s": "timestamp"})
    frame[WELL_COLUMN] = well_id or settings.drilling.well_name
    return FrameSource(frame, time_column="timestamp")
