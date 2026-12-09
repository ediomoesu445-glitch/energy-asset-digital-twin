"""Ingestion tests.

Schema-shape tests run against the real files in data/raw/ and skip cleanly
when those are absent, so a clone without data still gets a green suite.
Paths come from config.toml; nothing here hardcodes a location.
"""

from __future__ import annotations

import duckdb
import pandas as pd
import pytest

from src.config import load_settings
from src.ingestion import warehouse
from src.ingestion.drilling import (
    describe_columns,
    is_index_artefact,
    looks_like_unit,
    split_header,
)
from src.ingestion.pipeline import load_all
from src.ingestion.production import (
    DAILY_EXPECTED_COLUMNS,
    build_wells,
    load_daily_production,
    load_monthly_production,
    snake_case,
)

SETTINGS = load_settings()

EXPECTED_DAILY_ROWS = 15_634
EXPECTED_DAILY_COLUMNS = 24
EXPECTED_BOREHOLES = 7

requires_production = pytest.mark.skipif(
    not SETTINGS.production_path.is_file(),
    reason=f"production workbook absent: {SETTINGS.production_path}",
)
requires_drilling = pytest.mark.skipif(
    not SETTINGS.drilling_path.is_file(),
    reason=f"drilling export absent: {SETTINGS.drilling_path}",
)


# --------------------------------------------------------------------------
# Header parsing: no data files needed
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("Weight on Bit [kkgf]", ("Weight on Bit", "kkgf")),
        ("Weight on Bit (kkgf)", ("Weight on Bit", "kkgf")),
        ("Weight on Bit kkgf", ("Weight on Bit", "kkgf")),
        ("Time s", ("Time", "s")),
        ("Rate of Penetration m/h", ("Rate of Penetration", "m/h")),
        ("Pump 1 Stroke Rate 1/min", ("Pump 1 Stroke Rate", "1/min")),
        ("Bit run number unitless", ("Bit run number", "unitless")),
        ("Mud Density Out g/cm3", ("Mud Density Out", "g/cm3")),
        (
            "MWD Gamma Ray (API BH corrected) gAPI",
            ("MWD Gamma Ray (API BH corrected)", "gAPI"),
        ),
        ("String weight (rot,avg) kkgf", ("String weight (rot,avg)", "kkgf")),
        # "0" is not unit-like, so the header is left whole rather than split.
        ("Unnamed: 0", ("Unnamed: 0", None)),
    ],
)
def test_split_header(header: str, expected: tuple[str, str | None]) -> None:
    assert split_header(header) == expected


def test_bare_integer_is_not_a_unit() -> None:
    """Protects "Unnamed: 0" from being read as a name plus a unit."""
    assert not looks_like_unit("0")
    assert not looks_like_unit("")
    assert looks_like_unit("kkgf")


@pytest.mark.parametrize("header", ["", "  ", "Unnamed: 0", "Unnamed: 0.1"])
def test_index_artefacts_detected(header: str) -> None:
    assert is_index_artefact(header)


@pytest.mark.parametrize("header", ["Time s", "Weight on Bit kkgf"])
def test_real_columns_are_not_artefacts(header: str) -> None:
    assert not is_index_artefact(header)


def test_snake_case_prefixes_leading_digit() -> None:
    """DuckDB tolerates it, but a leading digit is not a valid identifier."""
    assert snake_case("1/2ft ROP m/h") == "c_1_2ft_rop_m_h"
    assert snake_case("Weight on Bit kkgf") == "weight_on_bit_kkgf"


def test_describe_columns_deduplicates() -> None:
    frame = describe_columns(["Mud Density In g/cm3", "Mud Density In g/cm3.1"])
    assert frame["column_name"].is_unique


def test_metadata_avoids_reserved_word() -> None:
    """"column" is reserved in DuckDB; the metadata tables must not use it."""
    frame = describe_columns(["Time s"])
    assert "column" not in frame.columns
    assert "column_name" in frame.columns


# --------------------------------------------------------------------------
# Production workbook
# --------------------------------------------------------------------------


@pytest.fixture(scope="session")
def daily() -> pd.DataFrame:
    return load_daily_production(SETTINGS)


@requires_production
def test_daily_production_shape(daily: pd.DataFrame) -> None:
    assert daily.shape == (EXPECTED_DAILY_ROWS, EXPECTED_DAILY_COLUMNS)


@requires_production
def test_daily_production_columns(daily: pd.DataFrame) -> None:
    assert tuple(daily.columns) == DAILY_EXPECTED_COLUMNS


@requires_production
def test_daily_production_borehole_count(daily: pd.DataFrame) -> None:
    assert daily["NPD_WELL_BORE_NAME"].nunique() == EXPECTED_BOREHOLES


@requires_production
def test_dateprd_parses_to_datetime(daily: pd.DataFrame) -> None:
    column = daily[SETTINGS.production.date_column]
    assert pd.api.types.is_datetime64_any_dtype(column)
    assert column.notna().all(), "every DATEPRD value must parse"


@requires_production
def test_dateprd_range_is_plausible(daily: pd.DataFrame) -> None:
    column = daily[SETTINGS.production.date_column]
    assert pd.Timestamp("2007-01-01") <= column.min()
    assert column.max() <= pd.Timestamp("2018-01-01")
    assert column.min() < column.max()


@requires_production
def test_monthly_production_loads() -> None:
    monthly = load_monthly_production(SETTINGS)
    assert not monthly.empty
    assert "period" in monthly.columns
    assert pd.api.types.is_datetime64_any_dtype(monthly["period"])


@requires_production
def test_build_wells_matches_borehole_count(daily: pd.DataFrame) -> None:
    wells = build_wells(daily, SETTINGS.production.date_column)
    assert len(wells) == EXPECTED_BOREHOLES
    assert wells["npd_well_bore_name"].is_unique


@requires_production
def test_converted_wellbores_keep_both_roles(daily: pd.DataFrame) -> None:
    """15/9-F-1 C and 15/9-F-5 were converted producer -> injector.

    They must stay one row each with both roles recorded, not split into two
    wellbores by WELL_TYPE.
    """
    wells = build_wells(daily, SETTINGS.production.date_column)
    roles = wells.set_index("npd_well_bore_name")["well_types"]
    for name in ("15/9-F-1 C", "15/9-F-5"):
        assert set(roles[name].split(", ")) == {"OP", "WI"}


# --------------------------------------------------------------------------
# Warehouse
# --------------------------------------------------------------------------

DRILLING_SAMPLE_ROWS = 2_000


@pytest.fixture(scope="session")
def loaded_warehouse(tmp_path_factory: pytest.TempPathFactory) -> tuple[object, str]:
    """Build a throwaway warehouse; drilling is bounded to keep tests quick."""
    path = tmp_path_factory.mktemp("warehouse") / "test.duckdb"
    include_drilling = SETTINGS.drilling_path.is_file()
    report = load_all(
        SETTINGS,
        include_drilling=include_drilling,
        drilling_max_rows=DRILLING_SAMPLE_ROWS,
        warehouse_path=path,
    )
    return report, str(path)


@requires_production
def test_core_tables_created(loaded_warehouse: tuple[object, str]) -> None:
    _, path = loaded_warehouse
    con = duckdb.connect(path, read_only=True)
    try:
        names = warehouse.table_names(con)
    finally:
        con.close()
    expected = {warehouse.WELLS_TABLE, warehouse.DAILY_TABLE, warehouse.MONTHLY_TABLE}
    assert expected <= set(names)


@requires_production
def test_warehouse_daily_production_shape(loaded_warehouse: tuple[object, str]) -> None:
    """The daily_production TABLE, not just the DataFrame, has the right shape."""
    _, path = loaded_warehouse
    con = duckdb.connect(path, read_only=True)
    try:
        rows = warehouse.row_count(con, warehouse.DAILY_TABLE)
        columns = warehouse.column_names(con, warehouse.DAILY_TABLE)
        boreholes = con.execute(
            f'SELECT count(DISTINCT "NPD_WELL_BORE_NAME") FROM "{warehouse.DAILY_TABLE}"'
        ).fetchone()[0]
    finally:
        con.close()

    assert rows == EXPECTED_DAILY_ROWS
    assert len(columns) == EXPECTED_DAILY_COLUMNS
    assert boreholes == EXPECTED_BOREHOLES


@requires_production
def test_warehouse_dates_survive_round_trip(loaded_warehouse: tuple[object, str]) -> None:
    _, path = loaded_warehouse
    con = duckdb.connect(path, read_only=True)
    try:
        frame = con.execute(
            f'SELECT min("DATEPRD") AS lo, max("DATEPRD") AS hi '
            f'FROM "{warehouse.DAILY_TABLE}"'
        ).fetch_df()
    finally:
        con.close()
    assert pd.api.types.is_datetime64_any_dtype(frame["lo"])
    assert frame.loc[0, "lo"] < frame.loc[0, "hi"]


@requires_drilling
def test_drilling_timeseries_ingested(loaded_warehouse: tuple[object, str]) -> None:
    report, path = loaded_warehouse
    con = duckdb.connect(path, read_only=True)
    try:
        rows = warehouse.row_count(con, warehouse.DRILLING_TABLE)
        columns = warehouse.column_names(con, warehouse.DRILLING_TABLE)
    finally:
        con.close()

    assert rows == DRILLING_SAMPLE_ROWS
    assert len(columns) > 100, "the export is wide; expect 200+ curves"
    assert not any(column.startswith("unnamed") for column in columns)
    assert report.mean_drilling_missing_pct is not None


@requires_drilling
def test_drilling_missingness_is_high(loaded_warehouse: tuple[object, str]) -> None:
    """WITSML exports are sparse; a dense result means the parse went wrong."""
    report, _ = loaded_warehouse
    assert report.drilling_missingness is not None
    assert set(report.drilling_missingness.columns) == {
        "column_name",
        "n_missing",
        "n_rows",
        "missing_pct",
    }
    assert report.mean_drilling_missing_pct > 50.0
