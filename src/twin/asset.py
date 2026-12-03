"""Asset-level twin: a field of wells, and the rollup across them.

The asset index is **production-weighted**, not a plain mean. On Volve, 15/9-F-12
and 15/9-F-14 together account for 84.9% of field oil while 15/9-F-15 D
accounts for 1.5%; averaging their health equally would let a rounding error on
a marginal well outweigh a real problem on the one that matters.

The rollup deliberately does *not* cap the asset status on its worst well.
With five wells there is nearly always one in intervention, and an asset light
that is permanently red tells an operator nothing. The per-status counts are
reported alongside instead, so a red well is visible without dominating.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from src.config import Settings, load_settings
from src.twin.health import AMBER, GREEN, RED, classify
from src.twin.state import WellMetadata
from src.twin.well import SavedForecaster, Well, load_anomaly_scores

WELL_COLUMN = "NPD_WELL_BORE_NAME"


@dataclass
class AssetHealth:
    """Asset rollup: one index, plus the distribution behind it."""

    index: float
    status: str
    n_wells: int
    counts: dict[str, int] = field(default_factory=dict)
    worst_well: str | None = None
    weights: dict[str, float] = field(default_factory=dict)

    def __str__(self) -> str:
        spread = ", ".join(f"{k}={v}" for k, v in self.counts.items() if v)
        return f"{self.status.upper()} {self.index:.1f}/100 across {self.n_wells} wells ({spread})"


class Asset:
    """Digital twin of a field: a named collection of well twins."""

    def __init__(self, name: str, wells: Iterable[Well] | None = None) -> None:
        self.name = name
        self.wells: dict[str, Well] = {}
        for well in wells or []:
            self.add(well)

    def add(self, well: Well) -> Well:
        self.wells[well.metadata.well_id] = well
        return well

    def __getitem__(self, well_id: str) -> Well:
        return self.wells[well_id]

    def __len__(self) -> int:
        return len(self.wells)

    def __contains__(self, well_id: object) -> bool:
        return well_id in self.wells

    # -- ingestion ---------------------------------------------------------

    def update(self, tick: pd.Series | dict[str, Any]) -> Well:
        """Route one record to its well by ``NPD_WELL_BORE_NAME``.

        Raises:
            KeyError: If the record names a well the asset does not hold.
                Silently dropping it would make the twin quietly incomplete.
        """
        record = dict(tick)
        well_id = record.get(WELL_COLUMN) or record.get("well_id")
        if well_id is None:
            raise KeyError(
                f"tick carries no {WELL_COLUMN!r}; cannot route it to a well"
            )
        if well_id not in self.wells:
            raise KeyError(
                f"unknown well {well_id!r}; asset holds {sorted(self.wells)}"
            )
        well = self.wells[well_id]
        well.update(record)
        return well

    def replay(self, ticks: Iterable[pd.Series | dict[str, Any]]) -> Asset:
        """Feed a stream of records, routing each to its well."""
        for tick in ticks:
            self.update(tick)
        return self

    # -- reporting ---------------------------------------------------------

    def snapshot(self) -> pd.DataFrame:
        """One row per well: state, indicators, health, status."""
        rows = [well.snapshot() for well in self.wells.values()]
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).sort_values("well_id").reset_index(drop=True)

    def health(self) -> AssetHealth:
        """Production-weighted rollup of well health."""
        reports = {
            well_id: well.health() for well_id, well in self.wells.items()
        }
        scored = {
            well_id: report
            for well_id, report in reports.items()
            if not math.isnan(report.index)
        }
        counts = {
            GREEN: sum(1 for r in reports.values() if r.status == GREEN),
            AMBER: sum(1 for r in reports.values() if r.status == AMBER),
            RED: sum(1 for r in reports.values() if r.status == RED),
        }
        if not scored:
            return AssetHealth(
                index=math.nan, status=RED, n_wells=len(reports), counts=counts
            )

        # Weight by current oil rate, falling back to an equal share for a
        # well that is shut in or not reporting.
        raw: dict[str, float] = {}
        for well_id in scored:
            oil = self.wells[well_id].state.oil
            raw[well_id] = float(oil) if oil and oil > 0 else 0.0
        if sum(raw.values()) <= 0:
            raw = dict.fromkeys(scored, 1.0)

        total = sum(raw.values())
        weights = {well_id: value / total for well_id, value in raw.items()}
        index = sum(scored[w].index * weights[w] for w in scored)
        worst = min(scored, key=lambda w: scored[w].index)

        return AssetHealth(
            index=float(min(max(index, 0.0), 100.0)),
            status=classify(index),
            n_wells=len(reports),
            counts=counts,
            worst_well=worst,
            weights=weights,
        )

    @classmethod
    def from_warehouse(
        cls,
        name: str = "VOLVE",
        *,
        settings: Settings | None = None,
        well_ids: Iterable[str] | None = None,
        attach_models: bool = True,
    ) -> Asset:
        """Build an asset from the warehouse ``wells`` dimension table.

        Saved forecasters and persisted anomaly scores are attached when they
        exist; a well with neither still works, its health index simply
        redistributes the missing weight.
        """
        from src.ingestion.warehouse import connect

        settings = settings or load_settings()
        con = connect(settings, read_only=True)
        try:
            wells = con.execute('SELECT * FROM "wells"').fetch_df()
        finally:
            con.close()

        asset = cls(name)
        wanted = set(well_ids) if well_ids is not None else None
        for _, row in wells.iterrows():
            metadata = WellMetadata.from_row(row)
            if wanted is not None and metadata.well_id not in wanted:
                continue
            forecaster = None
            scores = flags = None
            if attach_models:
                forecaster = SavedForecaster.load(metadata.well_id, settings)
                scores, flags = load_anomaly_scores(metadata.well_id, settings)
            asset.add(
                Well(
                    metadata,
                    forecaster=forecaster,
                    anomaly_scores=scores,
                    anomaly_flags=flags,
                )
            )
        return asset

    def __repr__(self) -> str:
        return f"<Asset {self.name}: {len(self.wells)} wells>"
