"""Splitting, lag/rolling construction, scaling and leakage-guard tests.

Synthetic fixtures are fabricated; the two tests that run against the real
workbook skip cleanly when data/raw/ is empty.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import load_settings
from src.features.drilling import fill_sparse_channels
from src.features.lags import add_lags, add_rolling
from src.features.production import (
    FORECAST_DRIVERS,
    LEAKAGE_COLUMNS,
    LEAKAGE_DERIVED_COLUMNS,
    TARGET_COLUMN,
    LeakageError,
    add_kpis,
    assert_no_leakage,
    build_production_features,
)
from src.features.scaling import ScalingError, fit_scaler, scale_split
from src.features.splits import SplitError, chronological_split
from src.ingestion.production import load_daily_production

WELL = "NPD_WELL_BORE_NAME"
DATE = "DATEPRD"

SETTINGS = load_settings()
requires_production = pytest.mark.skipif(
    not SETTINGS.production_path.is_file(),
    reason=f"production workbook absent: {SETTINGS.production_path}",
)


@pytest.fixture
def two_wells() -> pd.DataFrame:
    """Two wells whose lifetimes overlap.

    Deliberate: well B's *training* period overlaps well A's *test* period, so
    a global chronological check would fail while the correct per-well check
    passes. That is what makes the per-well guarantee worth testing.
    """
    rng = np.random.default_rng(0)
    frames = []
    for name, start in [("SYN-A", "2014-01-01"), ("SYN-B", "2014-03-01")]:
        dates = pd.date_range(start, periods=100, freq="D")
        n = len(dates)
        frames.append(
            pd.DataFrame(
                {
                    DATE: dates,
                    WELL: name,
                    TARGET_COLUMN: np.linspace(1000, 200, n) + rng.normal(0, 5, n),
                    "BORE_GAS_VOL": np.linspace(90000, 20000, n),
                    "BORE_WAT_VOL": np.linspace(10, 800, n),
                    "BORE_WI_VOL": np.zeros(n),
                    "ON_STREAM_HRS": np.full(n, 24.0),
                    "AVG_DOWNHOLE_PRESSURE": np.linspace(250, 180, n),
                    "AVG_DOWNHOLE_TEMPERATURE": np.full(n, 105.0),
                    "AVG_CHOKE_SIZE_P": np.full(n, 60.0),
                    "AVG_WHP_P": np.linspace(70, 30, n),
                    "AVG_WHT_P": np.full(n, 65.0),
                    "AVG_ANNULUS_PRESS": np.full(n, 12.0),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


# ==========================================================================
# (a) Chronology: no test timestamp may precede any train timestamp, per well
# ==========================================================================


def test_no_test_timestamp_precedes_train_per_well(two_wells: pd.DataFrame) -> None:
    """The headline guarantee: train strictly precedes test, well by well."""
    split = chronological_split(two_wells, test_size=0.2)

    for well in two_wells[WELL].unique():
        train_dates = split.train.loc[split.train[WELL] == well, DATE]
        test_dates = split.test.loc[split.test[WELL] == well, DATE]
        assert not train_dates.empty and not test_dates.empty
        assert train_dates.max() < test_dates.min(), (
            f"{well}: train ends {train_dates.max()}, test starts {test_dates.min()}"
        )
    assert split.is_chronological()


def test_wells_overlap_globally_but_not_within_a_well(two_wells: pd.DataFrame) -> None:
    """Confirms the fixture is actually adversarial.

    Well B's training rows fall inside well A's test window, so a global
    min/max check would report a violation that per-well splitting does not.
    """
    split = chronological_split(two_wells, test_size=0.2)
    a_test_start = split.test.loc[split.test[WELL] == "SYN-A", DATE].min()
    b_train_end = split.train.loc[split.train[WELL] == "SYN-B", DATE].max()
    assert b_train_end > a_test_start
    assert split.is_chronological()


def test_split_holds_out_roughly_the_requested_fraction(two_wells: pd.DataFrame) -> None:
    split = chronological_split(two_wells, test_size=0.2)
    for well in two_wells[WELL].unique():
        n_test = (split.test[WELL] == well).sum()
        assert n_test == pytest.approx(20, abs=1)


def test_split_never_shuffles(two_wells: pd.DataFrame) -> None:
    """Every train row precedes every test row within a well, and the union is
    the input: nothing is dropped, duplicated or reordered across the cut."""
    split = chronological_split(two_wells, test_size=0.2)
    assert split.n_train + split.n_test == len(two_wells)
    combined = pd.concat([split.train, split.test]).sort_values([WELL, DATE])
    expected = two_wells.sort_values([WELL, DATE])
    pd.testing.assert_frame_equal(
        combined.reset_index(drop=True), expected.reset_index(drop=True)
    )


def test_duplicate_dates_do_not_straddle_the_cut() -> None:
    """A date appearing twice must land wholly on one side."""
    dates = list(pd.date_range("2014-01-01", periods=9, freq="D"))
    dates.insert(8, dates[8])  # duplicate the date that lands on the boundary
    frame = pd.DataFrame({DATE: dates, WELL: "SYN-A", TARGET_COLUMN: 1.0})
    split = chronological_split(frame, test_size=0.2)
    assert split.train[DATE].max() < split.test[DATE].min()


def test_time_strategy_also_chronological(two_wells: pd.DataFrame) -> None:
    split = chronological_split(two_wells, test_size=0.2, strategy="time")
    assert split.is_chronological()


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.5])
def test_invalid_test_size_rejected(two_wells: pd.DataFrame, bad: float) -> None:
    with pytest.raises(SplitError):
        chronological_split(two_wells, test_size=bad)


def test_non_datetime_date_column_rejected(two_wells: pd.DataFrame) -> None:
    two_wells[DATE] = two_wells[DATE].astype(str)
    with pytest.raises(SplitError, match="must be datetime"):
        chronological_split(two_wells)


@requires_production
def test_chronology_holds_on_the_real_workbook() -> None:
    """Same guarantee, on all seven real wellbores."""
    daily = load_daily_production(SETTINGS)
    split = chronological_split(daily, test_size=0.2)
    for well in daily[WELL].dropna().unique():
        train_dates = split.train.loc[split.train[WELL] == well, DATE]
        test_dates = split.test.loc[split.test[WELL] == well, DATE]
        assert train_dates.max() < test_dates.min(), well
    assert split.is_chronological()
    assert split.n_train + split.n_test == len(daily)


# ==========================================================================
# (b) Leakage: co-produced volumes must never reach the feature matrix
# ==========================================================================


def test_leakage_columns_absent_from_feature_matrix(two_wells: pd.DataFrame) -> None:
    """The headline guarantee: no BORE_GAS_VOL or BORE_WAT_VOL, in any form."""
    _, features = build_production_features(two_wells)

    for banned in LEAKAGE_COLUMNS:
        assert banned not in features
        assert not any(feature.startswith(f"{banned}_") for feature in features), (
            f"a feature derived from {banned} reached the matrix: "
            f"{[f for f in features if f.startswith(banned)]}"
        )
    for derived in LEAKAGE_DERIVED_COLUMNS:
        assert derived not in features


def test_feature_matrix_contains_the_intended_drivers(two_wells: pd.DataFrame) -> None:
    _, features = build_production_features(two_wells)
    for driver in FORECAST_DRIVERS:
        assert driver in features, driver
    assert "uptime" in features
    assert f"{TARGET_COLUMN}_lag1" in features


def test_target_itself_is_not_a_feature(two_wells: pd.DataFrame) -> None:
    """Its lags are legitimate; the contemporaneous value is the answer."""
    _, features = build_production_features(two_wells)
    assert TARGET_COLUMN not in features


def test_kpis_are_computed_but_withheld(two_wells: pd.DataFrame) -> None:
    """water_cut and GOR exist on the frame for reporting, not as features."""
    frame, features = build_production_features(two_wells)
    assert "water_cut" in frame.columns
    assert "gor" in frame.columns
    assert "water_cut" not in features
    assert "gor" not in features


@pytest.mark.parametrize(
    "offender",
    ["BORE_GAS_VOL", "BORE_WAT_VOL", "BORE_GAS_VOL_lag1", "water_cut", "gor",
     "BORE_WAT_VOL_roll7_mean"],
)
def test_assert_no_leakage_catches(offender: str) -> None:
    with pytest.raises(LeakageError):
        assert_no_leakage(["ON_STREAM_HRS", offender])


def test_assert_no_leakage_allows_clean_features() -> None:
    assert_no_leakage([*FORECAST_DRIVERS, "BORE_OIL_VOL_lag1", "uptime"])


def test_guard_matches_on_stem_boundaries() -> None:
    """Prefix matching is intentional: anything built on water_cut is water cut."""
    with pytest.raises(LeakageError):
        assert_no_leakage(["water_cut_lag1"])
    # Columns that merely share a word are not flagged.
    assert_no_leakage(["water_injection_rate", "BORE_OIL_VOL_lag1", "cut_depth"])


@requires_production
def test_no_leakage_on_the_real_workbook() -> None:
    daily = load_daily_production(SETTINGS)
    _, features = build_production_features(daily)
    for banned in LEAKAGE_COLUMNS:
        assert not any(f == banned or f.startswith(f"{banned}_") for f in features)


# ==========================================================================
# Lags and rolling windows
# ==========================================================================


@pytest.fixture
def ramp() -> pd.DataFrame:
    return pd.DataFrame(
        {
            DATE: pd.date_range("2014-01-01", periods=10, freq="D"),
            WELL: "SYN-A",
            "value": np.arange(1.0, 11.0),
        }
    )


def test_lag_shifts_by_one(ramp: pd.DataFrame) -> None:
    result = add_lags(ramp, ["value"], [1])
    assert pd.isna(result["value_lag1"].iloc[0])
    assert result["value_lag1"].iloc[1] == 1.0
    assert result["value_lag1"].iloc[9] == 9.0


def test_rolling_excludes_the_current_row(ramp: pd.DataFrame) -> None:
    """The leakage that hides inside a moving average.

    At row 3 (value 4) a shifted 3-window must average rows 1,2,3 -> 2.0.
    An unshifted window would average 2,3,4 -> 3.0 and hand the model a third
    of the answer.
    """
    result = add_rolling(ramp, ["value"], [3], stats=("mean",), shift=1)
    assert result["value_roll3_mean"].iloc[3] == pytest.approx(2.0)
    assert result["value_roll3_mean"].iloc[3] != pytest.approx(3.0)


def test_rolling_leading_rows_are_null(ramp: pd.DataFrame) -> None:
    result = add_rolling(ramp, ["value"], [3], stats=("mean",), shift=1)
    assert result["value_roll3_mean"].iloc[:3].isna().all()


def test_lags_do_not_cross_well_boundaries() -> None:
    frame = pd.DataFrame(
        {
            DATE: list(pd.date_range("2014-01-01", periods=3, freq="D")) * 2,
            WELL: ["SYN-A"] * 3 + ["SYN-B"] * 3,
            "value": [1.0, 2.0, 3.0, 100.0, 200.0, 300.0],
        }
    )
    result = add_lags(frame, ["value"], [1]).sort_values([WELL, DATE])
    first_of_b = result[result[WELL] == "SYN-B"].iloc[0]
    assert pd.isna(first_of_b["value_lag1"]), "lag reached into the previous well"


def test_rolling_does_not_cross_well_boundaries() -> None:
    frame = pd.DataFrame(
        {
            DATE: list(pd.date_range("2014-01-01", periods=4, freq="D")) * 2,
            WELL: ["SYN-A"] * 4 + ["SYN-B"] * 4,
            "value": [1.0, 2.0, 3.0, 4.0, 100.0, 200.0, 300.0, 400.0],
        }
    )
    result = add_rolling(
        frame, ["value"], [2], stats=("mean",), shift=1
    ).sort_values([WELL, DATE])
    b_rows = result[result[WELL] == "SYN-B"]
    assert b_rows["value_roll2_mean"].iloc[:2].isna().all()
    assert b_rows["value_roll2_mean"].iloc[2] == pytest.approx(150.0)


@pytest.mark.parametrize("bad_lag", [0, -1])
def test_non_positive_lag_rejected(ramp: pd.DataFrame, bad_lag: int) -> None:
    """Lag 0 is the present; a negative lag is the future."""
    with pytest.raises(ValueError, match="lags must all be >= 1"):
        add_lags(ramp, ["value"], [bad_lag])


def test_negative_shift_rejected(ramp: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="shift must be >= 0"):
        add_rolling(ramp, ["value"], [3], shift=-1)


# ==========================================================================
# Scaling
# ==========================================================================


def test_scaler_fitted_on_train_only(two_wells: pd.DataFrame) -> None:
    """The fitted mean must match the training rows, not the whole frame."""
    split = chronological_split(two_wells, test_size=0.2)
    scaled, fitted = scale_split(split, ["AVG_DOWNHOLE_PRESSURE"])

    assert fitted.n_fit_rows == split.n_train
    assert fitted.scaler.mean_[0] == pytest.approx(
        split.train["AVG_DOWNHOLE_PRESSURE"].mean()
    )
    assert fitted.scaler.mean_[0] != pytest.approx(
        two_wells["AVG_DOWNHOLE_PRESSURE"].mean()
    )
    # Train is centred; test is not, because it was only transformed.
    assert scaled.train["AVG_DOWNHOLE_PRESSURE"].mean() == pytest.approx(0.0, abs=1e-9)
    assert abs(scaled.test["AVG_DOWNHOLE_PRESSURE"].mean()) > 0.1


def test_scaler_round_trips(two_wells: pd.DataFrame) -> None:
    split = chronological_split(two_wells, test_size=0.2)
    scaled, fitted = scale_split(split, ["AVG_WHP_P"])
    restored = fitted.inverse_transform(scaled.test)
    pd.testing.assert_series_equal(
        restored["AVG_WHP_P"], split.test["AVG_WHP_P"], check_exact=False
    )


def test_scaler_rejects_non_numeric(two_wells: pd.DataFrame) -> None:
    with pytest.raises(ScalingError, match="non-numeric"):
        fit_scaler(two_wells, [WELL])


def test_scaler_rejects_empty_frame(two_wells: pd.DataFrame) -> None:
    with pytest.raises(ScalingError, match="empty"):
        fit_scaler(two_wells.iloc[0:0], ["AVG_WHP_P"])


def test_scaler_preserves_nulls() -> None:
    frame = pd.DataFrame({"x": [1.0, np.nan, 3.0, 5.0]})
    fitted = fit_scaler(frame, ["x"])
    assert fitted.transform(frame)["x"].isna().sum() == 1


# ==========================================================================
# KPIs
# ==========================================================================


def test_kpi_definitions() -> None:
    frame = pd.DataFrame(
        {
            "BORE_OIL_VOL": [100.0, 0.0, 50.0],
            "BORE_GAS_VOL": [10000.0, 500.0, 0.0],
            "BORE_WAT_VOL": [100.0, 10.0, 0.0],
            "ON_STREAM_HRS": [24.0, 12.0, 25.0],
        }
    )
    result = add_kpis(frame)
    assert result["water_cut"].iloc[0] == pytest.approx(0.5)  # 100/(100+100)
    assert result["gor"].iloc[0] == pytest.approx(100.0)  # 10000/100
    assert result["uptime"].iloc[0] == pytest.approx(1.0)
    assert result["uptime"].iloc[1] == pytest.approx(0.5)


def test_kpis_avoid_division_by_zero() -> None:
    frame = pd.DataFrame(
        {
            "BORE_OIL_VOL": [0.0],
            "BORE_GAS_VOL": [500.0],
            "BORE_WAT_VOL": [0.0],
            "ON_STREAM_HRS": [0.0],
        }
    )
    result = add_kpis(frame)
    assert pd.isna(result["water_cut"].iloc[0])
    assert pd.isna(result["gor"].iloc[0])
    assert np.isfinite(result[["water_cut", "gor"]].to_numpy()).sum() == 0


def test_uptime_clipped_at_one() -> None:
    """20 real rows report 25 on-stream hours."""
    frame = pd.DataFrame({"ON_STREAM_HRS": [25.0]})
    assert add_kpis(frame)["uptime"].iloc[0] == pytest.approx(1.0)


# ==========================================================================
# Drilling gap filling
# ==========================================================================


@pytest.fixture
def sparse_log() -> pd.DataFrame:
    """Samples every minute; a value at t0, then a 30-minute blackout."""
    times = pd.to_datetime(
        [
            "2009-06-27T16:00:00Z",
            "2009-06-27T16:01:00Z",
            "2009-06-27T16:02:00Z",
            "2009-06-27T16:32:00Z",
            "2009-06-27T16:33:00Z",
        ]
    )
    return pd.DataFrame({"time_s": times, "hookload": [75.0, None, None, None, 80.0]})


def test_fill_bridges_short_gaps(sparse_log: pd.DataFrame) -> None:
    filled = fill_sparse_channels(
        sparse_log, index_column="time_s", max_gap=pd.Timedelta("5min")
    )
    assert filled["hookload"].iloc[1] == pytest.approx(75.0)
    assert filled["hookload"].iloc[2] == pytest.approx(75.0)


def test_fill_refuses_to_cross_a_blackout(sparse_log: pd.DataFrame) -> None:
    """30 minutes with no sample is a logging outage, not a held value.

    Filling it would fabricate a flat line an anomaly detector reads as normal.
    """
    filled = fill_sparse_channels(
        sparse_log, index_column="time_s", max_gap=pd.Timedelta("5min")
    )
    assert pd.isna(filled["hookload"].iloc[3])
    assert filled["hookload"].iloc[4] == pytest.approx(80.0)


def test_interpolate_bounded_by_enclosing_gap(sparse_log: pd.DataFrame) -> None:
    filled = fill_sparse_channels(
        sparse_log,
        index_column="time_s",
        method="interpolate",
        max_gap=pd.Timedelta("5min"),
    )
    assert filled["hookload"].isna().iloc[1:4].all()


def test_fill_requires_datetime_index(sparse_log: pd.DataFrame) -> None:
    sparse_log["time_s"] = range(len(sparse_log))
    with pytest.raises(ValueError, match="must be datetime"):
        fill_sparse_channels(sparse_log, index_column="time_s")
