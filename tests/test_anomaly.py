"""Anomaly-detection tests.

The load-bearing ones are structural: a training threshold must come from
training data alone, an autoencoder window must never span a logging gap, and
the stuck-pipe heuristic must stay silent unless all three of its channels move
together; otherwise it is just a general-purpose alarm with a specific name.

Fixtures are fabricated, per the CLAUDE.md rule on real records.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.anomaly.autoencoder import windows_from_runs
from src.anomaly.combine import (
    combine_scores,
    detector_agreement,
    label_events,
    normalise_score,
)
from src.anomaly.features import (
    CHANNELS,
    DEPTH_CHANNELS,
    TIME,
    build_features,
    chronological_split_masks,
    chronological_train_mask,
    contiguous_blocks,
    resample_channels,
)
from src.anomaly.isolation import IsolationForestDetector
from src.anomaly.spc import (
    calibrate_spc_threshold,
    ewma_chart,
    rolling_control_chart,
    spc_flag,
    spc_scores,
)
from src.anomaly.stuck_pipe import (
    rolling_slope,
    slope_scales,
    stuck_pipe_flag,
    stuck_pipe_score,
)
from src.features.quality import (
    PHYSICAL_RANGES,
    STUCK_CHECK_CHANNELS,
    mask_implausible,
    mask_stuck_values,
    range_violations,
    stuck_value_report,
    stuck_value_runs,
)

N = 900


@pytest.fixture
def raw_log() -> pd.DataFrame:
    """A fabricated WITSML-shaped export, 1 Hz, using the real column names."""
    rng = np.random.default_rng(3)
    times = pd.date_range("2009-06-27T17:00:00Z", periods=N, freq="1s")
    frame = pd.DataFrame({TIME: times})
    base = {
        "hookload": 80.0,
        "standpipe_pressure": 12000.0,
        "surface_torque": 14.0,
        "rop": 25.0,
        "rpm": 120.0,
        "mud_flow": 2500.0,
        "wob": 8.0,
        "mud_density": 1.35,
    }
    for channel, column in CHANNELS.items():
        frame[column] = base[channel] * (1 + rng.normal(0, 0.01, N))
    frame[DEPTH_CHANNELS["hole_depth"]] = np.linspace(2000.0, 2050.0, N)
    frame[DEPTH_CHANNELS["bit_depth"]] = np.linspace(2000.0, 2050.0, N)
    return frame


# ==========================================================================
# Resampling and regime flags
# ==========================================================================


def test_resample_drops_duplicate_and_null_timestamps(raw_log: pd.DataFrame) -> None:
    """The real table carries 2 null and 43 duplicate timestamps."""
    polluted = pd.concat([raw_log, raw_log.iloc[:5]], ignore_index=True)
    polluted.loc[len(polluted)] = polluted.iloc[0].copy()
    polluted.loc[len(polluted) - 1, TIME] = pd.NaT

    result = resample_channels(polluted, bin_size="10s")
    assert result.index.is_unique
    assert result.index.is_monotonic_increasing
    assert not result.index.isna().any()


def test_resample_renames_to_logical_channels(raw_log: pd.DataFrame) -> None:
    result = resample_channels(raw_log, bin_size="10s")
    assert set(CHANNELS) <= set(result.columns)
    assert "hookload" in result.columns
    assert "weight_on_hook_kkgf" not in result.columns


def test_regime_flags_detect_drilling(raw_log: pd.DataFrame) -> None:
    features = build_features(raw_log, bin_size="10s")
    assert features.frame["is_on_bottom"].all()
    assert features.frame["is_drilling"].all()


def test_off_bottom_is_not_drilling(raw_log: pd.DataFrame) -> None:
    raw_log[DEPTH_CHANNELS["bit_depth"]] -= 50.0  # pulled off bottom
    features = build_features(raw_log, bin_size="10s")
    assert not features.frame["is_drilling"].any()


def test_tier_a_denser_than_tier_b(raw_log: pd.DataFrame) -> None:
    raw_log.loc[400:, CHANNELS["standpipe_pressure"]] = np.nan
    raw_log.loc[400:, CHANNELS["surface_torque"]] = np.nan
    features = build_features(raw_log, bin_size="10s")
    assert features.tier_a_complete().sum() > features.tier_b_complete().sum()


# ==========================================================================
# Physical masking
# ==========================================================================


def test_mask_blanks_exactly_what_range_violations_counts() -> None:
    """Counting and masking must share one definition of plausible."""
    frame = pd.DataFrame(
        {
            "rop": [10.0, 2000.0, -5.0, 40.0],
            "surface_torque": [12.0, 15.0, -300.0, 11.0],
        }
    )
    mapping = {"rop": "rop", "surface_torque": "surface_torque"}
    counted = range_violations(frame, mapping).set_index("channel")["n_violating"]
    masked = mask_implausible(frame, mapping)

    assert masked["rop"].isna().sum() == counted["rop"] == 2
    assert masked["surface_torque"].isna().sum() == counted["surface_torque"] == 1
    assert masked["rop"].iloc[0] == 10.0


def test_masking_leaves_plausible_values_untouched() -> None:
    frame = pd.DataFrame({"rop": [10.0, 40.0, 300.0]})
    masked = mask_implausible(frame, {"rop": "rop"})
    assert masked["rop"].notna().all()
    assert PHYSICAL_RANGES["rop"] == (0.0, 500.0)


# ==========================================================================
# Blocks, windows and the chronological rule
# ==========================================================================


def test_contiguous_blocks_finds_runs() -> None:
    mask = pd.Series([True, True, False, True, True, True, False, True])
    assert contiguous_blocks(mask) == [(0, 1), (3, 5), (7, 7)]
    assert contiguous_blocks(mask, min_length=3) == [(3, 5)]


def test_contiguous_blocks_empty() -> None:
    assert contiguous_blocks(pd.Series([False, False])) == []


def test_windows_never_span_a_gap() -> None:
    """A window stitched across a logging blackout splices unrelated moments."""
    values = np.arange(40, dtype=float).reshape(-1, 1)
    valid = pd.Series([True] * 15 + [False] * 5 + [True] * 20)
    windows, ends = windows_from_runs(values, valid, window=10)

    # Runs are 0..14 and 20..39; windows must lie wholly inside one of them.
    for window, end in zip(windows, ends, strict=True):
        start = end - 9
        assert (start <= 14 and end <= 14) or (start >= 20)
        # Values are the row index, so a spanned gap shows as a jump.
        assert np.all(np.diff(window.ravel()) == 1)


def test_windows_require_a_full_run() -> None:
    values = np.arange(10, dtype=float).reshape(-1, 1)
    valid = pd.Series([True] * 4 + [False] + [True] * 5)
    windows, _ = windows_from_runs(values, valid, window=8)
    assert len(windows) == 0


def test_chronological_train_mask_takes_the_earliest() -> None:
    """Rule 2 applies to unsupervised work: no random subset of 'normal'."""
    eligible = pd.Series([True] * 10, index=pd.date_range("2009-01-01", periods=10, freq="h"))
    train = chronological_train_mask(eligible, train_fraction=0.6)
    assert train.sum() == 6
    assert train.iloc[:6].all()
    assert not train.iloc[6:].any()


def test_chronological_train_mask_skips_ineligible() -> None:
    eligible = pd.Series([False, True, True, False, True, True])
    train = chronological_train_mask(eligible, train_fraction=0.5)
    assert train.sum() == 2
    assert list(np.flatnonzero(train.to_numpy())) == [1, 2]


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.5])
def test_invalid_train_fraction_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="train_fraction"):
        chronological_train_mask(pd.Series([True, True]), train_fraction=bad)


# ==========================================================================
# Isolation Forest
# ==========================================================================


def test_isolation_forest_scores_nan_where_incomplete(raw_log: pd.DataFrame) -> None:
    """Missing channels are not imputed; they score NaN."""
    features = build_features(raw_log, bin_size="10s")
    frame = features.frame
    detector = IsolationForestDetector(features.tier_a, contamination=0.05).fit(frame)

    holed = frame.copy()
    holed.iloc[5:10, holed.columns.get_loc("rop")] = np.nan
    scores = detector.score(holed)
    assert scores.iloc[5:10].isna().all()
    assert scores.iloc[20:30].notna().all()


def test_isolation_forest_threshold_comes_from_training(raw_log: pd.DataFrame) -> None:
    features = build_features(raw_log, bin_size="10s")
    detector = IsolationForestDetector(features.tier_a, contamination=0.1).fit(
        features.frame
    )
    expected = float(np.quantile(detector.train_scores_, 0.9))
    assert detector.threshold_ == pytest.approx(expected)


def test_isolation_forest_requires_fitting(raw_log: pd.DataFrame) -> None:
    features = build_features(raw_log, bin_size="10s")
    with pytest.raises(RuntimeError, match="not been fitted"):
        IsolationForestDetector(features.tier_a).score(features.frame)


# ==========================================================================
# SPC
# ==========================================================================


def test_spc_fires_on_a_step_excursion() -> None:
    rng = np.random.default_rng(0)
    values = pd.Series(np.r_[rng.normal(10, 0.1, 300), rng.normal(20, 0.1, 50)])
    chart = rolling_control_chart(values, window=60, k=3.0)
    assert chart["out_of_control"].iloc[300:320].any()


def test_spc_quiet_on_clean_data() -> None:
    rng = np.random.default_rng(1)
    values = pd.Series(rng.normal(10, 0.1, 500))
    chart = rolling_control_chart(values, window=60, k=3.0)
    # A 3-sigma chart on clean noise should fire on well under 2% of points.
    assert chart["out_of_control"].mean() < 0.02


def test_spc_limits_exclude_the_current_point() -> None:
    """Otherwise a large excursion inflates its own sigma and hides."""
    values = pd.Series([10.0] * 100 + [1000.0])
    chart = rolling_control_chart(values, window=50, k=3.0)
    assert bool(chart["out_of_control"].iloc[-1])


def test_ewma_catches_a_small_sustained_shift() -> None:
    rng = np.random.default_rng(2)
    values = pd.Series(np.r_[rng.normal(10, 0.1, 300), rng.normal(10.4, 0.1, 100)])
    chart = ewma_chart(values, span=60, k=3.0)
    assert chart["out_of_control"].iloc[300:].any()


def test_spc_flag_requires_multiple_channels() -> None:
    scores = pd.DataFrame({"spc_fraction": [0.0, 1 / 6, 2 / 6, 5 / 6]})
    flags = spc_flag(scores, min_channels=2, n_channels=6)
    assert list(flags) == [False, False, True, True]


def test_spc_scores_covers_every_channel() -> None:
    frame = pd.DataFrame({"a": np.arange(200.0), "b": np.arange(200.0)})
    scores = spc_scores(frame, ["a", "b"], window=30)
    assert {"spc_a", "spc_b", "spc_fraction", "spc_max_sigma"} <= set(scores.columns)


# ==========================================================================
# Stuck pipe
# ==========================================================================


def _signature_frame(n: int = 400, *, stuck: bool) -> pd.DataFrame:
    """Normal drilling, optionally with a stuck-pipe signature at the end."""
    rng = np.random.default_rng(11)
    torque = 14.0 + rng.normal(0, 0.05, n)
    rop = 25.0 + rng.normal(0, 0.1, n)
    spp = 12000.0 + rng.normal(0, 20, n)
    if stuck:
        ramp = np.linspace(0, 1, 120)
        torque[-120:] += 6.0 * ramp  # torque climbing
        rop[-120:] -= 20.0 * ramp  # ROP dying
        spp[-120:] += 3000.0 * ramp  # standpipe pressure building
    return pd.DataFrame(
        {"surface_torque": torque, "rop": rop, "standpipe_pressure": spp}
    )


def test_stuck_pipe_fires_on_the_signature() -> None:
    normal = _signature_frame(stuck=False)
    scales = slope_scales(normal, window=30)
    scored = stuck_pipe_score(_signature_frame(stuck=True), scales, window=30)
    assert scored["stuck_pipe_score"].iloc[-100:].max() > 0.5
    assert stuck_pipe_flag(scored, threshold=0.5, min_run=6).iloc[-100:].any()


def test_stuck_pipe_quiet_on_normal_drilling() -> None:
    normal = _signature_frame(stuck=False)
    scales = slope_scales(normal, window=30)
    scored = stuck_pipe_score(normal, scales, window=30)
    assert not stuck_pipe_flag(scored, threshold=0.5, min_run=6).any()


def test_stuck_pipe_needs_all_three_channels_to_move() -> None:
    """Torque alone rises on a formation change; that is not stuck pipe."""
    normal = _signature_frame(stuck=False)
    scales = slope_scales(normal, window=30)
    torque_only = normal.copy()
    torque_only["surface_torque"] = torque_only["surface_torque"] + np.linspace(0, 8, len(normal))
    scored = stuck_pipe_score(torque_only, scales, window=30)
    assert scored["stuck_pipe_score"].max() < 0.1


def test_stuck_pipe_scores_nan_without_its_channels() -> None:
    frame = _signature_frame(stuck=True)
    frame.loc[:50, "standpipe_pressure"] = np.nan
    scales = slope_scales(_signature_frame(stuck=False), window=30)
    scored = stuck_pipe_score(frame, scales, window=30)
    assert scored["stuck_pipe_score"].iloc[:50].isna().all()


def test_stuck_pipe_missing_channel_raises() -> None:
    with pytest.raises(KeyError, match="stuck-pipe"):
        stuck_pipe_score(pd.DataFrame({"rop": [1.0, 2.0]}), {})


def test_rolling_slope_recovers_a_known_gradient() -> None:
    series = pd.Series(np.arange(100, dtype=float) * 3.0)
    slope = rolling_slope(series, window=20)
    assert slope.dropna().iloc[0] == pytest.approx(3.0)


# ==========================================================================
# Combination and events
# ==========================================================================


def test_normalise_score_uses_the_reference_distribution() -> None:
    reference = pd.Series(np.linspace(0, 10, 1001))
    # The lower anchor is the reference median (5.0), so anything at or below
    # it maps to zero; only the upper half of the distribution scores.
    scores = pd.Series([0.0, 5.0, 7.5, 10.0, 100.0])
    out = normalise_score(scores, reference=reference)
    assert out.iloc[0] == pytest.approx(0.0)
    assert out.iloc[1] == pytest.approx(0.0), "the median anchors zero"
    assert 0.0 < out.iloc[2] < 1.0
    assert out.iloc[4] == pytest.approx(1.0), "values beyond the reference clip"


def test_combined_score_stays_in_unit_interval() -> None:
    index = pd.RangeIndex(5)
    components = {
        "iforest": pd.Series([0.0, 0.5, 1.0, np.nan, 1.0], index=index),
        "autoencoder": pd.Series([0.0, 0.5, 1.0, 1.0, np.nan], index=index),
        "spc": pd.Series([0.0, 0.5, 1.0, 0.0, 0.0], index=index),
        "stuck_pipe": pd.Series([0.0, 0.5, 1.0, np.nan, np.nan], index=index),
    }
    combined = combine_scores(components)
    assert combined.between(0.0, 1.0).all()
    assert combined.iloc[0] == pytest.approx(0.0)
    assert combined.iloc[2] == pytest.approx(1.0)


def test_missing_components_do_not_drag_the_score_down() -> None:
    """A stretch with no standpipe pressure has no stuck-pipe term; the
    remaining detectors must not be diluted by the absence."""
    index = pd.RangeIndex(1)
    full = combine_scores(
        {
            "iforest": pd.Series([1.0], index=index),
            "autoencoder": pd.Series([1.0], index=index),
            "spc": pd.Series([1.0], index=index),
            "stuck_pipe": pd.Series([1.0], index=index),
        }
    )
    partial = combine_scores(
        {
            "iforest": pd.Series([1.0], index=index),
            "autoencoder": pd.Series([1.0], index=index),
            "spc": pd.Series([1.0], index=index),
            "stuck_pipe": pd.Series([np.nan], index=index),
        }
    )
    assert full.iloc[0] == pytest.approx(partial.iloc[0])


def test_label_events_drops_short_runs() -> None:
    index = pd.date_range("2009-06-27", periods=12, freq="10s")
    flag = pd.Series(
        [False, True, False, True, True, True, True, False, False, True, True, False],
        index=index,
    )
    events = label_events(flag, min_bins=3, bin_seconds=10.0)
    assert len(events) == 1
    assert events.iloc[0]["n_bins"] == 4
    assert events.iloc[0]["duration_min"] == pytest.approx(40 / 60, abs=0.01)


def test_detector_agreement_reports_chance_baseline() -> None:
    index = pd.RangeIndex(100)
    frame = pd.DataFrame(
        {
            "a_flag": pd.Series([True] * 10 + [False] * 90, index=index),
            "b_flag": pd.Series([True] * 10 + [False] * 90, index=index),
        }
    )
    agreement = detector_agreement(frame, ("a_flag", "b_flag"))
    row = agreement.iloc[0]
    assert row["jaccard"] == pytest.approx(1.0)
    assert row["both"] == 10
    assert row["expected_by_chance"] == pytest.approx(1.0)


# ==========================================================================
# Entry point
# ==========================================================================


def test_unknown_well_raises() -> None:
    from src.anomaly.pipeline import detect_anomalies

    with pytest.raises(ValueError, match="No drilling log for well"):
        detect_anomalies("15/9-F-12")


# ==========================================================================
# Frozen sensors - present, in range, and stale
# ==========================================================================


def _held_frame(
    n: int = 400, *, value: float = 42.78, hold: int = 300, freq: str = "10s"
) -> pd.DataFrame:
    """A channel that moves, then freezes at ``value`` for ``hold`` bins."""
    rng = np.random.default_rng(5)
    index = pd.date_range("2009-06-27T18:00:00Z", periods=n, freq=freq)
    rop = np.r_[25.0 + rng.normal(0, 0.5, n - hold), np.full(hold, value)]
    return pd.DataFrame({"rop": rop}, index=index)


def test_stuck_run_is_found_with_its_duration() -> None:
    frame = _held_frame(n=400, hold=300)  # 300 bins x 10s = 50 minutes
    runs = stuck_value_runs(frame["rop"], min_duration=pd.Timedelta("30min"))
    assert len(runs) == 1
    assert runs.iloc[0]["value"] == pytest.approx(42.78)
    assert runs.iloc[0]["n_bins"] == 300
    assert runs.iloc[0]["duration"] >= pd.Timedelta("49min")


def test_short_holds_are_not_flagged() -> None:
    """A minute of the same reading is unremarkable; half an hour is not."""
    frame = _held_frame(n=400, hold=6)  # 60 seconds
    assert stuck_value_runs(frame["rop"], min_duration=pd.Timedelta("30min")).empty


def test_zero_runs_are_ignored_by_default() -> None:
    """rpm, mud_flow and wob sit at zero for days - pumps off, not rotating.

    Those are real states. Flagging them would blank 76-89% of three channels
    for behaving correctly.
    """
    frame = _held_frame(n=400, hold=300, value=0.0)
    assert stuck_value_runs(frame["rop"], min_duration=pd.Timedelta("30min")).empty
    # ...unless the caller says zero is suspicious here.
    runs = stuck_value_runs(
        frame["rop"], min_duration=pd.Timedelta("30min"), ignore_values=()
    )
    assert len(runs) == 1


def test_stuck_check_survives_the_range_check() -> None:
    """The whole point: a held ROP of 42.78 m/h is inside 0-500 m/h.

    Range masking passes every one of the 135,815 held bins on the real log.
    """
    frame = _held_frame(n=400, hold=300, value=42.78)
    low, high = PHYSICAL_RANGES["rop"]
    assert low <= 42.78 <= high
    ranged = mask_implausible(frame, {"rop": "rop"})
    assert ranged["rop"].notna().all(), "range check cannot see a held value"

    stuck = mask_stuck_values(frame, min_duration=pd.Timedelta("30min"))
    assert stuck["rop"].isna().sum() == 299


def test_mask_keeps_the_first_sample_of_a_run() -> None:
    """The reading that started the hold is real; its repetitions are not."""
    frame = _held_frame(n=400, hold=300)
    masked = mask_stuck_values(frame, min_duration=pd.Timedelta("30min"))
    assert masked["rop"].iloc[100] == pytest.approx(42.78), "first of the run kept"
    assert masked["rop"].iloc[101:].isna().all()


def test_duration_not_row_count_defines_a_hold() -> None:
    """300 bins is 50 min on a 10s grid and 5 h on a 60s grid.

    A threshold counted in rows would mean different things on different
    grids - the same coupling bug the stuck-pipe slope window had.
    """
    fast = _held_frame(n=400, hold=60, freq="10s")  # 10 minutes
    slow = _held_frame(n=400, hold=60, freq="60s")  # 60 minutes
    threshold = pd.Timedelta("30min")
    assert stuck_value_runs(fast["rop"], min_duration=threshold).empty
    assert len(stuck_value_runs(slow["rop"], min_duration=threshold)) == 1


def test_tolerance_treats_near_constant_as_held() -> None:
    index = pd.date_range("2009-06-27T18:00:00Z", periods=300, freq="10s")
    drifting = pd.Series(42.78 + np.linspace(0, 0.004, 300), index=index)
    assert stuck_value_runs(drifting, min_duration=pd.Timedelta("30min")).empty
    runs = stuck_value_runs(
        drifting, min_duration=pd.Timedelta("30min"), tolerance=0.001
    )
    assert len(runs) == 1


def test_a_gap_breaks_a_run() -> None:
    """Two holds either side of a logging gap are two events, not one."""
    index = pd.date_range("2009-06-27T18:00:00Z", periods=400, freq="10s")
    values = np.full(400, 42.78)
    values[200] = np.nan
    runs = stuck_value_runs(
        pd.Series(values, index=index), min_duration=pd.Timedelta("10min")
    )
    assert len(runs) == 2


def test_datetime_index_is_required() -> None:
    with pytest.raises(ValueError, match="DatetimeIndex"):
        stuck_value_runs(pd.Series([1.0, 1.0, 1.0]))


def test_report_summarises_per_channel() -> None:
    frame = _held_frame(n=400, hold=300)
    report = stuck_value_report(
        frame, columns=("rop",), min_duration=pd.Timedelta("30min")
    )
    row = report.iloc[0]
    assert row["column_name"] == "rop"
    assert row["n_runs"] == 1
    assert row["n_held"] == 300
    assert row["pct_held"] == pytest.approx(75.0)


def test_default_channel_set_excludes_the_legitimately_constant() -> None:
    """hole_depth is flat 89.7% of the time because it is a step function;
    rpm / mud_flow / wob hold at zero, which is a real off state; mud_density
    holds across 121 separate runs, the signature of a mud programme rather
    than a frozen register."""
    assert "rop" in STUCK_CHECK_CHANNELS
    assert "hookload" in STUCK_CHECK_CHANNELS
    for spared in ("hole_depth", "bit_depth", "rpm", "mud_flow", "wob", "mud_density"):
        assert spared not in STUCK_CHECK_CHANNELS


def test_build_features_masks_stuck_by_default() -> None:
    """The two mask stages are independent and both default on."""
    # Must exceed the 30-minute default, or there is nothing to detect.
    index = pd.date_range("2009-06-27T18:00:00Z", periods=2_700, freq="1s")
    raw = pd.DataFrame({TIME: index})
    for channel, column in CHANNELS.items():
        raw[column] = 42.78 if channel == "rop" else 50.0
    raw[DEPTH_CHANNELS["hole_depth"]] = 2000.0
    raw[DEPTH_CHANNELS["bit_depth"]] = 2000.0

    held = build_features(raw, bin_size="10s", mask_stuck=True).frame
    kept = build_features(raw, bin_size="10s", mask_stuck=False).frame
    assert held["rop"].notna().sum() < kept["rop"].notna().sum()
    assert kept["rop"].notna().all()


# ==========================================================================
# Threshold calibration on unseen data
# ==========================================================================


def test_split_masks_are_disjoint_and_chronological() -> None:
    eligible = pd.Series(
        [True] * 100, index=pd.date_range("2009-06-27", periods=100, freq="10s")
    )
    fit, calib = chronological_split_masks(eligible, fit_fraction=0.6)
    assert fit.sum() == 60
    assert calib.sum() == 40
    assert not (fit & calib).any(), "a bin cannot be both fitted and calibrated on"
    # Fitting comes first: calibration must never precede it.
    assert np.flatnonzero(fit.to_numpy()).max() < np.flatnonzero(calib.to_numpy()).min()


def test_split_masks_only_use_eligible_bins() -> None:
    eligible = pd.Series(
        [False, True, True, False, True, True, True, True, False, True],
        index=pd.date_range("2009-06-27", periods=10, freq="10s"),
    )
    fit, calib = chronological_split_masks(eligible, fit_fraction=0.5)
    assert not (fit & ~eligible).any()
    assert not (calib & ~eligible).any()
    assert fit.sum() + calib.sum() == int(eligible.sum())


def test_isolation_forest_calibrates_to_the_target_rate() -> None:
    """A threshold from the fitting split is optimistic; one from unseen data
    is not. On the real log the fitted threshold flagged 4.21% of unseen
    normal drilling against a 1% target."""
    rng = np.random.default_rng(0)
    index = pd.date_range("2009-06-27", periods=4_000, freq="10s")
    columns = ["a", "b", "c"]
    frame = pd.DataFrame(
        rng.normal(0, 1, (4_000, 3)), columns=columns, index=index
    )
    fit_part, calib_part = frame.iloc[:2_000], frame.iloc[2_000:]

    det = IsolationForestDetector(columns, contamination=0.01).fit(fit_part)
    before = float((det.score(calib_part).dropna() > det.threshold_).mean())
    achieved = det.calibrate(calib_part, target_rate=0.01)

    assert achieved == pytest.approx(0.01, abs=0.004)
    after = float((det.score(calib_part).dropna() > det.threshold_).mean())
    assert abs(after - 0.01) <= abs(before - 0.01), "calibration must not make it worse"
    assert det.calibrated_on == len(calib_part)


def test_calibration_moves_the_threshold() -> None:
    rng = np.random.default_rng(1)
    index = pd.date_range("2009-06-27", periods=3_000, freq="10s")
    frame = pd.DataFrame(rng.normal(0, 1, (3_000, 2)), columns=["a", "b"], index=index)
    det = IsolationForestDetector(["a", "b"], contamination=0.01).fit(frame.iloc[:1_500])
    fitted_threshold = det.threshold_
    det.calibrate(frame.iloc[1_500:], target_rate=0.01)
    assert det.threshold_ != fitted_threshold


def test_calibrate_on_empty_frame_is_not_fatal() -> None:
    rng = np.random.default_rng(2)
    index = pd.date_range("2009-06-27", periods=500, freq="10s")
    frame = pd.DataFrame(rng.normal(0, 1, (500, 2)), columns=["a", "b"], index=index)
    det = IsolationForestDetector(["a", "b"]).fit(frame)
    assert math.isnan(det.calibrate(frame.iloc[0:0]))


def test_spc_threshold_calibrates_to_the_target_rate() -> None:
    """The fixed '2 of 6 channels' rule has a flag rate that depends entirely
    on how noisy the well is; calibrating fixes it to a chosen rate."""
    rng = np.random.default_rng(3)
    index = pd.date_range("2009-06-27", periods=2_000, freq="10s")
    scores = pd.DataFrame(
        {"spc_fraction": rng.uniform(0, 1, 2_000)}, index=index
    )
    threshold = calibrate_spc_threshold(scores, target_rate=0.05)
    achieved = float(spc_flag(scores, threshold=threshold).mean())
    assert achieved == pytest.approx(0.05, abs=0.01)


def test_spc_flag_still_supports_the_fixed_rule() -> None:
    scores = pd.DataFrame({"spc_fraction": [0.0, 1 / 6, 2 / 6, 5 / 6]})
    assert list(spc_flag(scores, min_channels=2, n_channels=6)) == [
        False, False, True, True
    ]


def test_spc_calibration_handles_an_empty_frame() -> None:
    assert calibrate_spc_threshold(pd.DataFrame({"spc_fraction": []})) == 1.0
    assert calibrate_spc_threshold(pd.DataFrame()) == 1.0


def test_detectors_share_one_target_rate() -> None:
    """The point of the exercise: every detector aims at the same rate on
    unseen normal data, so the combined score's weights mean something."""
    rng = np.random.default_rng(4)
    index = pd.date_range("2009-06-27", periods=4_000, freq="10s")
    columns = ["a", "b", "c"]
    frame = pd.DataFrame(rng.normal(0, 1, (4_000, 3)), columns=columns, index=index)
    fit_part, calib_part = frame.iloc[:2_000], frame.iloc[2_000:]

    target = 0.02
    forest = IsolationForestDetector(columns, contamination=0.01).fit(fit_part)
    forest_rate = forest.calibrate(calib_part, target_rate=target)

    charts = spc_scores(calib_part, columns, window=30)
    spc_threshold = calibrate_spc_threshold(charts, target_rate=target)
    spc_rate = float(spc_flag(charts, threshold=spc_threshold).mean())

    for name, rate in (("iforest", forest_rate), ("spc", spc_rate)):
        assert rate == pytest.approx(target, abs=0.015), f"{name} missed the target"
