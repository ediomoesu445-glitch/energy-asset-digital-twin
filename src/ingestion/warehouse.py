"""DuckDB warehouse for the ingested Volve data.

One local file holds every ingested table. DuckDB is used rather than SQLite
because the drilling export is a wide analytical scan (200+ float columns);
columnar storage keeps that cheap. The file lives under ``data/processed/``
and is gitignored like everything else in ``data/``.

Tables written:

===========================  =================================================
``wells``                    wellbore dimension derived from daily production
``daily_production``         one row per wellbore per day
``monthly_production``       one row per wellbore per month
``drilling_timeseries``      the F-9 A export, one row per sample
``drilling_columns``         curve metadata: raw header, column, curve, unit
``drilling_missingness``     null count and percentage per drilling column
===========================  =================================================
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import duckdb
import pandas as pd

from src.config import Settings, load_settings

WELLS_TABLE = "wells"
DAILY_TABLE = "daily_production"
MONTHLY_TABLE = "monthly_production"
DRILLING_TABLE = "drilling_timeseries"
DRILLING_COLUMNS_TABLE = "drilling_columns"
DRILLING_MISSINGNESS_TABLE = "drilling_missingness"

CORE_TABLES = (WELLS_TABLE, DAILY_TABLE, MONTHLY_TABLE, DRILLING_TABLE)


def connect(
    settings: Settings | None = None,
    *,
    path: str | Path | None = None,
    read_only: bool = False,
) -> duckdb.DuckDBPyConnection:
    """Open (creating if needed) the warehouse database."""
    settings = settings or load_settings()
    target = Path(path) if path is not None else settings.paths.warehouse
    target.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(target), read_only=read_only)


def write_frame(
    con: duckdb.DuckDBPyConnection,
    table: str,
    frame: pd.DataFrame,
) -> int:
    """Replace ``table`` with the contents of ``frame``. Returns row count."""
    con.register("_incoming", frame)
    try:
        con.execute(f'CREATE OR REPLACE TABLE "{table}" AS SELECT * FROM _incoming')
    finally:
        con.unregister("_incoming")
    return len(frame)


def write_chunks(
    con: duckdb.DuckDBPyConnection,
    table: str,
    chunks: Iterable[pd.DataFrame],
) -> int:
    """Stream chunks into ``table``, replacing whatever was there.

    The first chunk defines the schema; later chunks are appended. Nothing is
    concatenated in memory, so a multi-hundred-megabyte export lands in the
    warehouse without ever existing as one frame.
    """
    total = 0
    iterator: Iterator[pd.DataFrame] = iter(chunks)
    for position, chunk in enumerate(iterator):
        con.register("_incoming", chunk)
        try:
            if position == 0:
                con.execute(f'CREATE OR REPLACE TABLE "{table}" AS SELECT * FROM _incoming')
            else:
                con.execute(f'INSERT INTO "{table}" SELECT * FROM _incoming')
        finally:
            con.unregister("_incoming")
        total += len(chunk)
    return total


def table_names(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Every table currently in the warehouse, alphabetically."""
    rows = con.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_schema = 'main' ORDER BY table_name"
    ).fetchall()
    return [row[0] for row in rows]


def row_count(con: duckdb.DuckDBPyConnection, table: str) -> int:
    """Number of rows in ``table``."""
    return int(con.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0])


def column_names(con: duckdb.DuckDBPyConnection, table: str) -> list[str]:
    """Column names of ``table``, in declaration order."""
    rows = con.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'main' AND table_name = ? ORDER BY ordinal_position",
        [table],
    ).fetchall()
    return [row[0] for row in rows]


def summarise(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    """Row count for every table in the warehouse."""
    return {name: row_count(con, name) for name in table_names(con)}
