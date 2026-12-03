"""The single entry point: read every source and populate the warehouse."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import Settings, load_settings
from src.ingestion import warehouse
from src.ingestion.drilling import (
    MissingnessAccumulator,
    describe_columns,
    is_index_artefact,
    iter_drilling_chunks,
    read_raw_headers,
)
from src.ingestion.production import (
    build_wells,
    load_daily_production,
    load_monthly_production,
)


@dataclass
class LoadReport:
    """What ``load_all`` actually wrote."""

    warehouse_path: Path
    tables: dict[str, int] = field(default_factory=dict)
    drilling_missingness: pd.DataFrame | None = None
    drilling_columns: pd.DataFrame | None = None

    @property
    def mean_drilling_missing_pct(self) -> float | None:
        """Mean per-column missingness across the drilling export."""
        if self.drilling_missingness is None or self.drilling_missingness.empty:
            return None
        return float(self.drilling_missingness["missing_pct"].mean())

    def __str__(self) -> str:
        lines = [f"warehouse: {self.warehouse_path}"]
        width = max((len(name) for name in self.tables), default=0)
        lines.extend(
            f"  {name:<{width}}  {count:>9,} rows" for name, count in self.tables.items()
        )
        mean_missing = self.mean_drilling_missing_pct
        if mean_missing is not None:
            lines.append(f"  mean drilling missingness: {mean_missing:.1f}%")
        return "\n".join(lines)


def _accumulating(
    chunks: Iterator[pd.DataFrame],
    accumulator: MissingnessAccumulator,
) -> Iterator[pd.DataFrame]:
    """Pass chunks through, tallying missingness on the way past."""
    for chunk in chunks:
        accumulator.update(chunk)
        yield chunk


def load_all(
    settings: Settings | None = None,
    *,
    include_drilling: bool = True,
    drilling_max_rows: int | None = None,
    warehouse_path: str | Path | None = None,
) -> LoadReport:
    """Read the production workbook and drilling export into the warehouse.

    Args:
        settings: Resolved configuration; loaded from config.toml when omitted.
        include_drilling: Skip the drilling export entirely when False. The
            production side alone takes seconds; the full drilling export is
            hundreds of megabytes.
        drilling_max_rows: Ingest only the first N drilling rows. ``None``
            ingests the whole file, streamed in chunks.
        warehouse_path: Override the warehouse location, e.g. a tmp_path in
            tests.

    Returns:
        A :class:`LoadReport` with the row count of every table written.
    """
    settings = settings or load_settings()

    daily = load_daily_production(settings)
    monthly = load_monthly_production(settings)
    wells = build_wells(daily, settings.production.date_column)

    con = warehouse.connect(settings, path=warehouse_path)
    try:
        warehouse.write_frame(con, warehouse.WELLS_TABLE, wells)
        warehouse.write_frame(con, warehouse.DAILY_TABLE, daily)
        warehouse.write_frame(con, warehouse.MONTHLY_TABLE, monthly)

        missingness: pd.DataFrame | None = None
        columns: pd.DataFrame | None = None

        if include_drilling:
            accumulator = MissingnessAccumulator()
            chunks = iter_drilling_chunks(settings, max_rows=drilling_max_rows)
            warehouse.write_chunks(
                con,
                warehouse.DRILLING_TABLE,
                _accumulating(chunks, accumulator),
            )
            missingness = accumulator.to_frame()
            headers = [
                h
                for h in read_raw_headers(settings.drilling_path)
                if not is_index_artefact(h)
            ]
            columns = describe_columns(headers)
            warehouse.write_frame(con, warehouse.DRILLING_COLUMNS_TABLE, columns)
            warehouse.write_frame(con, warehouse.DRILLING_MISSINGNESS_TABLE, missingness)

        report = LoadReport(
            warehouse_path=Path(con.execute("PRAGMA database_list").fetchone()[2]),
            tables=warehouse.summarise(con),
            drilling_missingness=missingness,
            drilling_columns=columns,
        )
    finally:
        con.close()

    return report
