"""Feature-layer tests.

All fixtures here are fabricated, not extracts of the real data, per the
CLAUDE.md rule about keeping real records out of the repository.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.features.drilling import channel_map, resolve_channels
from src.features.production import (
    add_daily_rates,
    add_on_stream_flags,
    find_calendar_gaps,
    find_shut_in_periods,
    summarise_on_stream,
    well_summary,
)
from src.features.quality import (
    production_violations,
    range_violations,
    timestamp_integrity,
)

WELL = "NPD_WELL_BORE_NAME"


@pytest.fixture
def daily() -> pd.DataFrame:
    """Two synthetic wellbores: one with a shut-in, one with a calendar gap."""
    # Well A: 10 consecutive days, shut in on days 3-5, half a day on day 7.
    a_dates = pd.date_range("2014-01-01", periods=10, freq="D")
    a_hours = [24.0, 24.0, 0.0, 0.0, 0.0, 24.0, 12.0, 24.0, 24.0, 24.0]
    a_oil = [100.0, 98.0, 0.0, 0.0, 0.0, 95.0, 46.0, 90.0, 88.0, 86.0]

    # Well B: days 1-3 then 7-8; days 4-6 have no row at all.
    b_dates = [
        pd.Timestamp("2014-01-01"),
        pd.Timestamp("2014-01-02"),
        pd.Timestamp("2014-01-03"),
        pd.Timestamp("2014-01-07"),
        pd.Timestamp("2014-01-08"),
    ]
    b_hours = [24.0, 24.0, 24.0, 24.0, 24.0]
    b_oil = [50.0, 49.0, 48.0, 45.0, 44.0]

    frame = pd.DataFrame(
        {
            "DATEPRD": list(a_dates) + b_dates,
            WELL: ["SYN-A"] * 10 + ["SYN-B"] * 5,
            "ON_STREAM_HRS": a_hours + b_hours,
            "BORE_OIL_VOL": a_oil + b_oil,
            "BORE_GAS_VOL": [x * 10 for x in a_oil + b_oil],
            "BORE_WAT_VOL": [x * 0.5 for x in a_oil + b_oil],
        }
    )
    return frame


def test_on_stream_flags(daily: pd.DataFrame) -> None:
    flagged = add_on_stream_flags(daily)
    assert flagged["is_on_stream"].sum() == 12
    assert flagged["is_shut_in"].sum() == 3
    assert flagged["uptime_fraction"].max() == 1.0
    assert flagged["uptime_fraction"].min() == 0.0


def test_null_on_stream_counts_as_shut_in(daily: pd.DataFrame) -> None:
    """An unreported day is not evidence of production."""
    daily.loc[0, "ON_STREAM_HRS"] = None
    flagged = add_on_stream_flags(daily)
    assert bool(flagged.loc[0, "is_shut_in"])


def test_daily_rates_do_not_divide_by_zero(daily: pd.DataFrame) -> None:
    rated = add_daily_rates(daily)
    shut = rated[rated["is_shut_in"]]
    assert shut["BORE_OIL_VOL_per_hr"].isna().all()
    half_day = rated[rated["on_stream_hrs_filled"] == 12.0].iloc[0]
    # 46 Sm3 over 12 h is the same hourly rate as 92 Sm3 over 24 h.
    assert half_day["BORE_OIL_VOL_per_hr"] == pytest.approx(46.0 / 12.0)


def test_shut_in_periods_found(daily: pd.DataFrame) -> None:
    runs = find_shut_in_periods(daily, min_days=1)
    assert len(runs) == 1
    run = runs.iloc[0]
    assert run[WELL] == "SYN-A"
    assert run["n_days"] == 3
    assert run["start"] == pd.Timestamp("2014-01-03")
    assert run["end"] == pd.Timestamp("2014-01-05")


def test_short_shut_ins_filtered(daily: pd.DataFrame) -> None:
    assert len(find_shut_in_periods(daily, min_days=4)) == 0


def test_calendar_gaps_found(daily: pd.DataFrame) -> None:
    """A missing row is not the same thing as a reported zero."""
    gaps = find_calendar_gaps(daily)
    assert len(gaps) == 1
    gap = gaps.iloc[0]
    assert gap[WELL] == "SYN-B"
    assert gap["n_missing_days"] == 3
    assert gap["gap_start"] == pd.Timestamp("2014-01-04")
    assert gap["gap_end"] == pd.Timestamp("2014-01-06")


def test_shut_in_and_gap_are_distinct(daily: pd.DataFrame) -> None:
    """SYN-B's absent days must not be reported as shut-ins."""
    runs = find_shut_in_periods(daily, min_days=1)
    assert "SYN-B" not in set(runs[WELL])


def test_on_stream_summary(daily: pd.DataFrame) -> None:
    summary = summarise_on_stream(daily).set_index(WELL)
    assert summary.loc["SYN-A", "n_shut_in"] == 3
    assert summary.loc["SYN-A", "n_partial"] == 1
    assert summary.loc["SYN-B", "n_shut_in"] == 0


def test_well_summary_shares_sum_to_100(daily: pd.DataFrame) -> None:
    summary = well_summary(daily)
    assert summary["oil_share_pct"].sum() == pytest.approx(100.0, abs=0.2)
    assert summary.iloc[0][WELL] == "SYN-A"


# --------------------------------------------------------------------------
# Channel resolution
# --------------------------------------------------------------------------


@pytest.fixture
def drilling_meta() -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = pd.DataFrame(
        {
            "raw_header": [
                "Weight On Hook kkgf",
                "Total Hookload kkgf",
                "Average Surface Torque kN.m",
                "Rate of penetration m/h",
            ],
            "column_name": [
                "weight_on_hook_kkgf",
                "total_hookload_kkgf",
                "average_surface_torque_kn_m",
                "rate_of_penetration_m_h",
            ],
            "curve": [
                "Weight On Hook",
                "Total Hookload",
                "Average Surface Torque",
                "Rate of penetration",
            ],
            "unit": ["kkgf", "kkgf", "kN.m", "m/h"],
        }
    )
    missingness = pd.DataFrame(
        {
            "column_name": [
                "weight_on_hook_kkgf",
                "total_hookload_kkgf",
                "average_surface_torque_kn_m",
                "rate_of_penetration_m_h",
            ],
            "missing_pct": [17.7, 79.4, 79.5, 17.7],
        }
    )
    return columns, missingness


def test_resolve_channels_prefers_densest(drilling_meta) -> None:
    """Two hookload curves exist; the fuller one must win."""
    columns, missingness = drilling_meta
    resolved = resolve_channels(columns, missingness)
    mapping = channel_map(resolved)
    assert mapping["hookload"] == "weight_on_hook_kkgf"
    assert mapping["rop"] == "rate_of_penetration_m_h"


def test_resolve_channels_respects_max_missing(drilling_meta) -> None:
    columns, missingness = drilling_meta
    resolved = resolve_channels(columns, missingness, max_missing_pct=50.0)
    assert "surface_torque" not in set(resolved["channel"])
    assert "hookload" in set(resolved["channel"])


def test_unmatched_channels_are_omitted(drilling_meta) -> None:
    columns, missingness = drilling_meta
    resolved = resolve_channels(columns, missingness, patterns={"nonexistent": r"zzz"})
    assert resolved.empty


# --------------------------------------------------------------------------
# Physical plausibility
# --------------------------------------------------------------------------


def test_range_violations_counts_both_tails() -> None:
    frame = pd.DataFrame({"rop_col": [10.0, -5.0, 2000.0, 50.0, None]})
    report = range_violations(frame, {"rop": "rop_col"})
    row = report.iloc[0]
    assert row["n_present"] == 4
    assert row["n_below"] == 1
    assert row["n_above"] == 1
    assert row["pct_violating"] == pytest.approx(50.0)


def test_range_violations_skips_absent_channels() -> None:
    frame = pd.DataFrame({"rop_col": [10.0]})
    report = range_violations(frame, {"rop": "rop_col", "rpm": "missing_col"})
    assert set(report["channel"]) == {"rop"}


def test_production_violations_flags_negatives_and_long_days(daily: pd.DataFrame) -> None:
    daily.loc[0, "BORE_WAT_VOL"] = -12.0
    daily.loc[1, "ON_STREAM_HRS"] = 25.0
    report = production_violations(daily).set_index("column_name")
    assert report.loc["BORE_WAT_VOL", "n_negative"] == 1
    assert report.loc["ON_STREAM_HRS", "n_over_24h"] == 1
    assert report.loc["BORE_OIL_VOL", "n_negative"] == 0


def test_timestamp_integrity() -> None:
    frame = pd.DataFrame(
        {
            "t": pd.to_datetime(
                ["2009-01-01", "2009-01-02", "2009-01-02", None, "2009-01-03"]
            )
        }
    )
    result = timestamp_integrity(frame, "t")
    assert result["n_rows"] == 5
    assert result["n_null"] == 1
    assert result["n_duplicate"] == 1
    assert result["is_monotonic"] is True
