"""One observation, on its way from history to the twin."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

WELL_COLUMN = "NPD_WELL_BORE_NAME"
DATE_COLUMN = "DATEPRD"


@dataclass(frozen=True)
class Tick:
    """A single timestamped record for a single entity.

    Frozen because a tick is a fact that has already happened. Publishers fan
    the same object out to several consumers, and one of them mutating it would
    change what the others see.
    """

    sequence: int
    timestamp: pd.Timestamp
    entity_id: str
    payload: Mapping[str, Any] = field(default_factory=dict)

    def as_record(
        self, *, entity_column: str = WELL_COLUMN, time_column: str = DATE_COLUMN
    ) -> dict[str, Any]:
        """Render as a record ``Asset.update`` / ``Well.update`` accepts.

        The entity and timestamp are written back under the column names the
        twin expects, so a consumer never has to know how a tick is shaped
        internally.
        """
        record = dict(self.payload)
        record[entity_column] = self.entity_id
        record[time_column] = self.timestamp
        return record

    def __str__(self) -> str:
        return f"#{self.sequence} {self.timestamp:%Y-%m-%d %H:%M:%S} {self.entity_id}"
