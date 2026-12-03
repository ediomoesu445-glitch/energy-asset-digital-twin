"""Structural metadata and live state for a wellbore.

Two things are deliberately separated. **Metadata** is what the well *is*
(identity, field, facility, the roles it has held) and changes on the timescale
of a workover. **State** is what the well *is doing right now*: the latest
sensor readings and volumes from one reporting period. The twin holds one of
each, and ``update`` replaces only the second.

``WellState`` mirrors the daily production schema because that is the record
the twin is fed. Every field is optional: real reporting is patchy, and a twin
that raises on a missing annulus pressure is not a twin, it is a liability.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Any

import pandas as pd

#: Daily-production column -> state attribute.
COLUMN_TO_FIELD: dict[str, str] = {
    "DATEPRD": "timestamp",
    "BORE_OIL_VOL": "oil",
    "BORE_GAS_VOL": "gas",
    "BORE_WAT_VOL": "water",
    "BORE_WI_VOL": "water_injected",
    "ON_STREAM_HRS": "on_stream_hrs",
    "AVG_DOWNHOLE_PRESSURE": "downhole_pressure",
    "AVG_DOWNHOLE_TEMPERATURE": "downhole_temperature",
    "AVG_ANNULUS_PRESS": "annulus_pressure",
    "AVG_CHOKE_SIZE_P": "choke_size",
    "AVG_WHP_P": "wellhead_pressure",
    "AVG_WHT_P": "wellhead_temperature",
    "DP_CHOKE_SIZE": "choke_dp",
}


def _to_float(value: Any) -> float | None:
    """Coerce to float, mapping anything unparseable to None."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if pd.isna(number) else number


@dataclass(frozen=True)
class WellMetadata:
    """What the well is. Stable across a run of the twin."""

    well_id: str
    npd_code: str | None = None
    wellbore_code: str | None = None
    field_name: str | None = None
    facility_name: str | None = None
    well_types: str | None = None
    first_date: pd.Timestamp | None = None
    last_date: pd.Timestamp | None = None

    @property
    def is_injector(self) -> bool:
        """Whether the well has ever been recorded as an injector.

        Two Volve wellbores (15/9-F-1 C and 15/9-F-5) carry both roles
        because they were converted mid-life, so this is not exclusive with
        being a producer.
        """
        return bool(self.well_types) and "WI" in str(self.well_types)

    @property
    def is_producer(self) -> bool:
        return bool(self.well_types) and "OP" in str(self.well_types)

    @classmethod
    def from_row(cls, row: pd.Series) -> WellMetadata:
        """Build from a row of the warehouse ``wells`` table."""
        return cls(
            well_id=str(row.get("npd_well_bore_name", row.get("well_id", "unknown"))),
            npd_code=_as_text(row.get("npd_well_bore_code")),
            wellbore_code=_as_text(row.get("well_bore_code")),
            field_name=_as_text(row.get("npd_field_name")),
            facility_name=_as_text(row.get("npd_facility_name")),
            well_types=_as_text(row.get("well_types")),
            first_date=_as_timestamp(row.get("first_date")),
            last_date=_as_timestamp(row.get("last_date")),
        )


def _as_text(value: Any) -> str | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    return str(value)


def _as_timestamp(value: Any) -> pd.Timestamp | None:
    if value is None:
        return None
    stamp = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(stamp) else stamp


@dataclass
class WellState:
    """What the well is doing, as of one reporting period."""

    timestamp: pd.Timestamp | None = None
    oil: float | None = None
    gas: float | None = None
    water: float | None = None
    water_injected: float | None = None
    on_stream_hrs: float | None = None
    downhole_pressure: float | None = None
    downhole_temperature: float | None = None
    annulus_pressure: float | None = None
    choke_size: float | None = None
    wellhead_pressure: float | None = None
    wellhead_temperature: float | None = None
    choke_dp: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_record(cls, record: pd.Series | dict[str, Any]) -> WellState:
        """Build from one daily-production record.

        Accepts either the NPD column names or the state field names, so a
        replayed warehouse row and a hand-built tick both work.
        """
        data = dict(record)
        values: dict[str, Any] = {}
        known = {f.name for f in fields(cls)} - {"extra"}

        for column, attribute in COLUMN_TO_FIELD.items():
            if column in data:
                values[attribute] = data.pop(column)
        for name in list(data):
            if name in known and name not in values:
                values[name] = data.pop(name)

        timestamp = _as_timestamp(values.pop("timestamp", None))
        numeric = {
            name: _to_float(value) for name, value in values.items() if name in known
        }
        return cls(timestamp=timestamp, extra=data, **numeric)

    def as_dict(self) -> dict[str, Any]:
        return {
            f.name: getattr(self, f.name) for f in fields(self) if f.name != "extra"
        }

    @property
    def is_on_stream(self) -> bool:
        return bool(self.on_stream_hrs and self.on_stream_hrs > 0)
