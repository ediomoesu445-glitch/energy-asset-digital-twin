"""Load the Volve production workbook into tidy DataFrames.

The workbook carries two sheets with quite different shapes: a wide daily
sheet using the NPD column names, and a narrow monthly summary using
human-readable headers. Both are normalised here so downstream code sees
snake_case columns and real datetimes.
"""

from __future__ import annotations

import re

import pandas as pd

from src.config import Settings, load_settings

#: The 24 columns the daily sheet is expected to carry, in order.
DAILY_EXPECTED_COLUMNS: tuple[str, ...] = (
    "DATEPRD",
    "WELL_BORE_CODE",
    "NPD_WELL_BORE_CODE",
    "NPD_WELL_BORE_NAME",
    "NPD_FIELD_CODE",
    "NPD_FIELD_NAME",
    "NPD_FACILITY_CODE",
    "NPD_FACILITY_NAME",
    "ON_STREAM_HRS",
    "AVG_DOWNHOLE_PRESSURE",
    "AVG_DOWNHOLE_TEMPERATURE",
    "AVG_DP_TUBING",
    "AVG_ANNULUS_PRESS",
    "AVG_CHOKE_SIZE_P",
    "AVG_CHOKE_UOM",
    "AVG_WHP_P",
    "AVG_WHT_P",
    "DP_CHOKE_SIZE",
    "BORE_OIL_VOL",
    "BORE_GAS_VOL",
    "BORE_WAT_VOL",
    "BORE_WI_VOL",
    "FLOW_KIND",
    "WELL_TYPE",
)

#: Daily columns that must end up numeric.
_DAILY_NUMERIC = (
    "ON_STREAM_HRS",
    "AVG_DOWNHOLE_PRESSURE",
    "AVG_DOWNHOLE_TEMPERATURE",
    "AVG_DP_TUBING",
    "AVG_ANNULUS_PRESS",
    "AVG_CHOKE_SIZE_P",
    "AVG_WHP_P",
    "AVG_WHT_P",
    "DP_CHOKE_SIZE",
    "BORE_OIL_VOL",
    "BORE_GAS_VOL",
    "BORE_WAT_VOL",
    "BORE_WI_VOL",
)


class SchemaMismatch(RuntimeError):
    """Raised when a sheet's columns do not match what the loader expects."""


def snake_case(name: object) -> str:
    """Normalise an arbitrary header into a safe snake_case identifier."""
    text = re.sub(r"[^\w]+", "_", str(name).strip().lower()).strip("_")
    return f"c_{text}" if text and text[0].isdigit() else text


def _strip_object_columns(frame: pd.DataFrame) -> pd.DataFrame:
    for column in frame.columns:
        if frame[column].dtype == "object" or frame[column].dtype == "str":
            frame[column] = frame[column].astype("string").str.strip()
    return frame


def load_daily_production(
    settings: Settings | None = None,
    *,
    strict: bool = True,
) -> pd.DataFrame:
    """Read the daily production sheet.

    Args:
        settings: Resolved configuration; loaded from config.toml when omitted.
        strict: Raise :class:`SchemaMismatch` if the columns differ from
            :data:`DAILY_EXPECTED_COLUMNS` rather than carrying on.

    Returns:
        One row per wellbore per production day, sorted by wellbore then date,
        with ``DATEPRD`` as datetime64.
    """
    settings = settings or load_settings()
    frame = pd.read_excel(
        settings.production_path,
        sheet_name=settings.production.daily_sheet,
        engine="openpyxl",
    )
    frame.columns = [str(column).strip() for column in frame.columns]

    actual = tuple(frame.columns)
    if strict and actual != DAILY_EXPECTED_COLUMNS:
        raise SchemaMismatch(
            "Daily sheet columns differ from expectations.\n"
            f"  expected ({len(DAILY_EXPECTED_COLUMNS)}): {list(DAILY_EXPECTED_COLUMNS)}\n"
            f"  actual   ({len(actual)}): {list(actual)}"
        )

    date_column = settings.production.date_column
    if date_column not in frame.columns:
        raise SchemaMismatch(
            f"Date column {date_column!r} absent. Columns present: {list(actual)}"
        )

    frame = _strip_object_columns(frame)
    frame[date_column] = pd.to_datetime(frame[date_column], errors="coerce")
    for column in _DAILY_NUMERIC:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    sort_keys = [c for c in ("NPD_WELL_BORE_NAME", date_column) if c in frame.columns]
    return frame.sort_values(sort_keys).reset_index(drop=True)


def load_monthly_production(settings: Settings | None = None) -> pd.DataFrame:
    """Read the monthly production sheet, normalised to snake_case.

    Adds a ``period`` column (first day of the reporting month) so the frame is
    time-indexable alongside the daily sheet.
    """
    settings = settings or load_settings()
    frame = pd.read_excel(
        settings.production_path,
        sheet_name=settings.production.monthly_sheet,
        engine="openpyxl",
    )
    frame.columns = [snake_case(column) for column in frame.columns]
    frame = _strip_object_columns(frame)

    for column in ("year", "month", "on_stream", "oil", "gas", "water", "gi", "wi"):
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    if {"year", "month"} <= set(frame.columns):
        frame["period"] = pd.to_datetime(
            {
                "year": frame["year"],
                "month": frame["month"],
                "day": 1,
            },
            errors="coerce",
        )

    sort_keys = [c for c in ("wellbore_name", "period") if c in frame.columns]
    return frame.sort_values(sort_keys).reset_index(drop=True)


#: Columns that identify a wellbore. Deliberately excludes WELL_TYPE and
#: FLOW_KIND. See :func:`build_wells`.
_WELL_IDENTITY = (
    "NPD_WELL_BORE_CODE",
    "NPD_WELL_BORE_NAME",
    "WELL_BORE_CODE",
    "NPD_FIELD_NAME",
    "NPD_FACILITY_NAME",
)


def _join_distinct(series: pd.Series) -> str:
    return ", ".join(sorted({str(value) for value in series.dropna()}))


def build_wells(daily: pd.DataFrame, date_column: str = "DATEPRD") -> pd.DataFrame:
    """Derive a one-row-per-wellbore dimension table.

    ``WELL_TYPE`` and ``FLOW_KIND`` are aggregated rather than used as keys.
    Two boreholes (15/9-F-1 C and 15/9-F-5) appear as both OP (producer) and
    WI (injector) because they were converted partway through field life.
    Treating role as part of the key would split them and yield 9 rows for 7
    wellbores.
    """
    identity = [column for column in _WELL_IDENTITY if column in daily.columns]
    if not identity:
        raise SchemaMismatch(
            f"No wellbore identity columns present. Columns: {list(daily.columns)}"
        )

    aggregations: dict[str, tuple[str, object]] = {}
    if "WELL_TYPE" in daily.columns:
        aggregations["well_types"] = ("WELL_TYPE", _join_distinct)
    if "FLOW_KIND" in daily.columns:
        aggregations["flow_kinds"] = ("FLOW_KIND", _join_distinct)
    if date_column in daily.columns:
        aggregations["first_date"] = (date_column, "min")
        aggregations["last_date"] = (date_column, "max")
        aggregations["n_days"] = (date_column, "size")

    grouped = daily.groupby(identity, dropna=False)
    wells = (grouped.agg(**aggregations).reset_index() if aggregations
             else daily[identity].drop_duplicates().reset_index(drop=True))
    wells.columns = [snake_case(column) for column in wells.columns]
    return wells.sort_values(wells.columns[0]).reset_index(drop=True)
