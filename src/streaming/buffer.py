"""The rolling window of recent ticks a dashboard reads.

Bounded on purpose. A replay of the full production record emits 15,634 ticks
and the drilling log 163,928; a dashboard wants the recent tail, not the
archive, and an unbounded list would grow without limit in a long-running
session. The warehouse remains the place to look things up historically.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator

import pandas as pd

from src.streaming.tick import Tick

DEFAULT_MAXLEN = 5_000


class RollingBuffer:
    """A bounded, ordered view of the most recent ticks."""

    def __init__(self, maxlen: int = DEFAULT_MAXLEN) -> None:
        if maxlen < 1:
            raise ValueError(f"maxlen must be >= 1, got {maxlen}")
        self.maxlen = maxlen
        self._ticks: deque[Tick] = deque(maxlen=maxlen)
        self._latest: dict[str, Tick] = {}

    def append(self, tick: Tick) -> None:
        self._ticks.append(tick)
        # Kept separately: a well's newest tick must stay reachable even after
        # it has aged out of the window, or a quiet well vanishes from the
        # dashboard rather than showing as stale.
        self._latest[tick.entity_id] = tick

    def extend(self, ticks: Iterable[Tick]) -> None:
        for tick in ticks:
            self.append(tick)

    def clear(self) -> None:
        self._ticks.clear()
        self._latest.clear()

    def __len__(self) -> int:
        return len(self._ticks)

    def __iter__(self) -> Iterator[Tick]:
        return iter(self._ticks)

    def __bool__(self) -> bool:
        return bool(self._ticks)

    @property
    def entities(self) -> list[str]:
        return sorted(self._latest)

    def latest(self, entity_id: str | None = None) -> Tick | None:
        """Most recent tick overall, or for one entity."""
        if entity_id is not None:
            return self._latest.get(entity_id)
        return self._ticks[-1] if self._ticks else None

    def latest_frame(self) -> pd.DataFrame:
        """One row per entity: its most recent tick."""
        if not self._latest:
            return pd.DataFrame()
        rows = [
            {"entity_id": tick.entity_id, "timestamp": tick.timestamp, **tick.payload}
            for tick in self._latest.values()
        ]
        return pd.DataFrame(rows).sort_values("entity_id").reset_index(drop=True)

    def frame(self, entity_id: str | None = None) -> pd.DataFrame:
        """The buffered window as a frame, oldest first."""
        ticks = [
            tick
            for tick in self._ticks
            if entity_id is None or tick.entity_id == entity_id
        ]
        if not ticks:
            return pd.DataFrame()
        rows = [
            {
                "sequence": tick.sequence,
                "entity_id": tick.entity_id,
                "timestamp": tick.timestamp,
                **tick.payload,
            }
            for tick in ticks
        ]
        return pd.DataFrame(rows)

    def __repr__(self) -> str:
        newest = self.latest()
        return (
            f"<RollingBuffer {len(self)}/{self.maxlen} ticks, "
            f"{len(self._latest)} entities, newest {newest}>"
        )
