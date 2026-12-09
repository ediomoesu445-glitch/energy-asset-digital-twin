"""Digital-twin tests.

The KPI cases carry hand-computed values in the assertions so a reader can
check the arithmetic without running anything. The health index is swept over
extremes (NaN, infinities, absurd magnitudes) because a composite that can
leave [0, 100] silently corrupts every dashboard downstream of it.

One test exists purely to prevent drift: the scalar KPIs here and the frame
KPIs in ``src.features.production`` are two implementations of one definition,
and they are asserted to agree.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.features.production import add_kpis
from src.twin.asset import Asset
from src.twin.health import (
    AMBER,
    GREEN,
    INDICATOR_BANDS,
    INDICATOR_WEIGHTS,
    RED,
    Band,
    classify,
    health_index,
)
from src.twin.indicators import (
    forecast_deviation,
    gas_oil_ratio,
    on_stream_efficiency,
    productivity_index,
    uptime,
    water_cut,
)
from src.twin.state import WellMetadata
from src.twin.well import Well

DATE = "DATEPRD"
WELL = "NPD_WELL_BORE_NAME"


# ==========================================================================
# KPI arithmetic, hand-checked
# ==========================================================================


@pytest.mark.parametrize(
    ("oil", "water", "expected"),
    [
        (100.0, 300.0, 0.75),  # 300 / 400
        (300.0, 100.0, 0.25),  # 100 / 400
        (500.0, 500.0, 0.50),  # 500 / 1000
        (1000.0, 0.0, 0.00),  # dry oil
        (0.0, 250.0, 1.00),  # pure water
        # F-12 over life: 6,833,320 / (4,579,610 + 6,833,320)
        (4_579_609.55, 6_833_320.37, 0.5987),
    ],
)
def test_water_cut_hand_checked(oil: float, water: float, expected: float) -> None:
    assert water_cut(oil, water) == pytest.approx(expected, abs=1e-4)


@pytest.mark.parametrize(("oil", "water"), [(0.0, 0.0), (None, 100.0), (100.0, None)])
def test_water_cut_undefined(oil, water) -> None:
    """No liquid means no meaningful water cut - NaN, never a division blowup."""
    assert math.isnan(water_cut(oil, water))


@pytest.mark.parametrize(
    ("gas", "oil", "expected"),
    [
        (15_000.0, 100.0, 150.0),  # 15000 / 100
        (1_000.0, 250.0, 4.0),
        (0.0, 100.0, 0.0),  # no gas
        # F-12 over life: 667,542,278 / 4,579,610
        (667_542_278.02, 4_579_609.55, 145.7635),
    ],
)
def test_gor_hand_checked(gas: float, oil: float, expected: float) -> None:
    assert gas_oil_ratio(gas, oil) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize(("gas", "oil"), [(500.0, 0.0), (500.0, -5.0), (None, 100.0)])
def test_gor_undefined_without_oil(gas, oil) -> None:
    assert math.isnan(gas_oil_ratio(gas, oil))


@pytest.mark.parametrize(
    ("hours", "expected"),
    [
        (24.0, 1.00),
        (18.0, 0.75),  # 18 / 24
        (12.0, 0.50),
        (6.0, 0.25),
        (0.0, 0.00),
        (25.0, 1.00),  # clipped: 20 real rows report 25 hours (DST artefact)
        (-1.0, 0.00),  # clipped
    ],
)
def test_uptime_hand_checked(hours: float, expected: float) -> None:
    assert uptime(hours) == pytest.approx(expected)


def test_uptime_undefined_when_unreported() -> None:
    assert math.isnan(uptime(None))


def test_on_stream_efficiency_hand_checked() -> None:
    """60 on-stream hours over 4 calendar days = 60 / 96."""
    assert on_stream_efficiency([24.0, 12.0, 0.0, 24.0]) == pytest.approx(0.625)


def test_on_stream_efficiency_counts_missing_as_zero() -> None:
    """An unreported day is not evidence of production."""
    assert on_stream_efficiency([24.0, None]) == pytest.approx(0.5)
    assert math.isnan(on_stream_efficiency([]))


@pytest.mark.parametrize(
    ("actual", "predicted", "expected"),
    [
        (90.0, 100.0, -0.10),  # 10% short
        (100.0, 100.0, 0.00),
        (130.0, 100.0, 0.30),  # 30% over
        (0.0, 250.0, -1.00),  # produced nothing
    ],
)
def test_forecast_deviation_hand_checked(actual, predicted, expected) -> None:
    assert forecast_deviation(actual, predicted) == pytest.approx(expected)


def test_forecast_deviation_needs_a_positive_forecast() -> None:
    assert math.isnan(forecast_deviation(100.0, 0.0))
    assert math.isnan(forecast_deviation(100.0, None))


def test_productivity_index_hand_checked() -> None:
    """100 Sm3/d over a 200 bar drawdown = 0.5 Sm3/d/bar."""
    assert productivity_index(100.0, 250.0, 50.0) == pytest.approx(0.5)
    assert math.isnan(productivity_index(100.0, 50.0, 250.0)), "negative drawdown"
    assert math.isnan(productivity_index(100.0, 200.0, 200.0)), "zero drawdown"


def test_scalar_kpis_match_the_frame_versions() -> None:
    """Two implementations of one definition must not drift apart.

    ``src.features.production.add_kpis`` computes these over a frame for
    features and EDA; ``src.twin.indicators`` computes them per record for the
    live twin. If someone changes one, this fails.
    """
    frame = pd.DataFrame(
        {
            "BORE_OIL_VOL": [100.0, 250.0, 0.0, 640.0],
            "BORE_GAS_VOL": [15_000.0, 1_000.0, 500.0, 90_000.0],
            "BORE_WAT_VOL": [300.0, 100.0, 0.0, 60.0],
            "ON_STREAM_HRS": [24.0, 18.0, 0.0, 25.0],
        }
    )
    computed = add_kpis(frame)
    for position in range(len(frame)):
        row = frame.iloc[position]
        scalar_wc = water_cut(row["BORE_OIL_VOL"], row["BORE_WAT_VOL"])
        frame_wc = computed["water_cut"].iloc[position]
        assert (math.isnan(scalar_wc) and pd.isna(frame_wc)) or scalar_wc == pytest.approx(
            frame_wc
        )

        scalar_gor = gas_oil_ratio(row["BORE_GAS_VOL"], row["BORE_OIL_VOL"])
        frame_gor = computed["gor"].iloc[position]
        assert (math.isnan(scalar_gor) and pd.isna(frame_gor)) or scalar_gor == pytest.approx(
            frame_gor
        )

        assert uptime(row["ON_STREAM_HRS"]) == pytest.approx(
            computed["uptime"].iloc[position]
        )


# ==========================================================================
# Health index: bounds are the load-bearing property
# ==========================================================================


def _sweep_values() -> list[float]:
    return [
        -1e9, -1e3, -1.0, -0.5, -0.1, 0.0, 0.1, 0.25, 0.5, 0.75, 0.95, 1.0,
        1.5, 10.0, 150.0, 400.0, 800.0, 1e4, 1e9,
        math.nan, math.inf, -math.inf,
    ]


def test_health_index_stays_within_0_100_over_extremes() -> None:
    """Sweep every indicator across absurd values; the composite must hold."""
    values = _sweep_values()
    rng = np.random.default_rng(0)
    for _ in range(3000):
        indicators = {name: float(rng.choice(values)) for name in INDICATOR_BANDS}
        report = health_index(indicators)
        if math.isnan(report.index):
            assert report.status == RED, "an unscoreable well is not healthy"
            continue
        assert 0.0 <= report.index <= 100.0, f"{report.index} from {indicators}"
        assert report.status in {GREEN, AMBER, RED}


def test_health_index_bounds_with_every_indicator_missing() -> None:
    report = health_index({})
    assert math.isnan(report.index)
    assert report.status == RED
    assert "no indicators" in report.reasons[0]


def test_health_index_bounds_with_partial_indicators() -> None:
    for name in INDICATOR_BANDS:
        report = health_index({name: 0.5})
        assert math.isnan(report.index) or 0.0 <= report.index <= 100.0


def test_perfect_well_is_green() -> None:
    report = health_index(
        {
            "uptime": 1.0,
            "water_cut": 0.10,
            "gor": 150.0,
            "forecast_deviation": 0.05,
            "anomaly": 0.0,
        }
    )
    assert report.index == pytest.approx(100.0)
    assert report.status == GREEN


def test_failing_well_is_red() -> None:
    report = health_index(
        {
            "uptime": 0.20,
            "water_cut": 0.99,
            "gor": 900.0,
            "forecast_deviation": -0.90,
            "anomaly": 0.95,
        }
    )
    assert report.index == pytest.approx(0.0)
    assert report.status == RED


# ==========================================================================
# Band arithmetic and the rule-based caps
# ==========================================================================


def test_band_anchors_are_exact() -> None:
    band = INDICATOR_BANDS["uptime"]
    assert band.score(0.95) == pytest.approx(100.0)
    assert band.score(0.70) == pytest.approx(50.0)
    assert band.score(0.30) == pytest.approx(0.0)


def test_band_interpolates_linearly() -> None:
    """Halfway between mid (0.70 -> 50) and best (0.95 -> 100) is 75."""
    assert INDICATOR_BANDS["uptime"].score(0.825) == pytest.approx(75.0)


def test_band_clamps_beyond_its_anchors() -> None:
    band = INDICATOR_BANDS["water_cut"]
    assert band.score(-5.0) == pytest.approx(100.0)
    assert band.score(50.0) == pytest.approx(0.0)


def test_lower_is_better_band_inverts() -> None:
    band = Band(best=0.0, mid=10.0, worst=20.0, higher_is_better=False)
    assert band.score(0.0) == 100.0
    assert band.score(10.0) == 50.0
    assert band.score(20.0) == 0.0


def test_shut_in_well_is_capped_red() -> None:
    """Excellent everything else does not make a shut-in well green."""
    report = health_index(
        {"uptime": 0.0, "water_cut": 0.05, "gor": 100.0,
         "forecast_deviation": 0.0, "anomaly": 0.0}
    )
    assert report.status == RED
    assert report.capped
    assert any("shut in" in reason for reason in report.reasons)


def test_watered_out_well_is_capped_red() -> None:
    report = health_index(
        {"uptime": 1.0, "water_cut": 0.96, "gor": 100.0,
         "forecast_deviation": 0.0, "anomaly": 0.0}
    )
    assert report.status == RED
    assert any("watered out" in reason for reason in report.reasons)


def test_anomaly_flag_caps_at_amber() -> None:
    report = health_index(
        {"uptime": 1.0, "water_cut": 0.05, "gor": 100.0,
         "forecast_deviation": 0.0, "anomaly": 0.0},
        anomaly_flagged=True,
    )
    assert report.index == pytest.approx(100.0)
    assert report.status == AMBER, "a flagged period cannot be green"


def test_missing_indicator_redistributes_weight() -> None:
    """A well with no anomaly feed must not be marked down for the absence."""
    complete = health_index(
        {"uptime": 1.0, "water_cut": 0.10, "gor": 150.0,
         "forecast_deviation": 0.05, "anomaly": 0.0}
    )
    partial = health_index(
        {"uptime": 1.0, "water_cut": 0.10, "gor": 150.0, "forecast_deviation": 0.05}
    )
    assert partial.index == pytest.approx(complete.index)
    assert sum(partial.weights_used.values()) == pytest.approx(1.0)
    assert "anomaly" not in partial.components


def test_weights_sum_to_one() -> None:
    assert sum(INDICATOR_WEIGHTS.values()) == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("index", "expected"), [(100.0, GREEN), (75.0, GREEN), (74.9, AMBER),
                            (50.0, AMBER), (49.9, RED), (0.0, RED)]
)
def test_classify_thresholds(index: float, expected: str) -> None:
    assert classify(index) == expected


# ==========================================================================
# Well state and update()
# ==========================================================================


@pytest.fixture
def metadata() -> WellMetadata:
    return WellMetadata(
        well_id="SYN-1", field_name="SYNTHETIC", facility_name="RIG-1", well_types="OP"
    )


def _tick(day: int, **overrides) -> dict:
    record = {
        DATE: pd.Timestamp("2014-01-01") + pd.Timedelta(days=day),
        WELL: "SYN-1",
        "BORE_OIL_VOL": 400.0,
        "BORE_GAS_VOL": 60_000.0,
        "BORE_WAT_VOL": 200.0,
        "ON_STREAM_HRS": 24.0,
        "AVG_DOWNHOLE_PRESSURE": 240.0,
        "AVG_WHP_P": 40.0,
    }
    record.update(overrides)
    return record


def test_update_refreshes_state(metadata: WellMetadata) -> None:
    well = Well(metadata)
    well.update(_tick(0))
    assert well.state.oil == 400.0
    assert well.uptime() == pytest.approx(1.0)
    assert well.water_cut() == pytest.approx(200.0 / 600.0)
    assert well.gor() == pytest.approx(150.0)

    well.update(_tick(1, **{"BORE_OIL_VOL": 200.0, "ON_STREAM_HRS": 12.0}))
    assert well.state.oil == 200.0
    assert well.uptime() == pytest.approx(0.5)


def test_update_rejects_out_of_order_ticks(metadata: WellMetadata) -> None:
    """Accepting a backwards tick silently corrupts every lag downstream."""
    well = Well(metadata)
    well.update(_tick(5))
    with pytest.raises(ValueError, match="precedes current state"):
        well.update(_tick(4))


def test_update_requires_a_timestamp(metadata: WellMetadata) -> None:
    well = Well(metadata)
    with pytest.raises(ValueError, match="timestamp"):
        well.update({"BORE_OIL_VOL": 100.0})


def test_history_buffer_is_bounded(metadata: WellMetadata) -> None:
    well = Well(metadata, history=10)
    well.replay(_tick(day) for day in range(25))
    assert len(well.history_frame()) == 10
    assert well.state.timestamp == pd.Timestamp("2014-01-25")


def test_on_stream_efficiency_over_history(metadata: WellMetadata) -> None:
    well = Well(metadata)
    well.replay(
        _tick(day, **{"ON_STREAM_HRS": hours})
        for day, hours in enumerate([24.0, 12.0, 0.0, 24.0])
    )
    assert well.on_stream_efficiency() == pytest.approx(0.625)


def test_indicators_are_all_present(metadata: WellMetadata) -> None:
    well = Well(metadata)
    well.update(_tick(0))
    indicators = well.indicators()
    for name in INDICATOR_BANDS:
        assert name in indicators


def test_health_without_forecast_or_anomaly(metadata: WellMetadata) -> None:
    """A well with no model attached still produces a bounded index."""
    well = Well(metadata)
    well.update(_tick(0))
    report = well.health()
    assert 0.0 <= report.index <= 100.0
    assert math.isnan(well.forecast_deviation())
    assert math.isnan(well.anomaly_score())


def test_anomaly_lookup_takes_the_latest_at_or_before(metadata: WellMetadata) -> None:
    scores = pd.Series(
        [0.1, 0.9, 0.2],
        index=pd.to_datetime(["2014-01-01", "2014-01-03", "2014-01-10"]),
    )
    well = Well(metadata, anomaly_scores=scores)
    well.update(_tick(4))  # 2014-01-05
    assert well.anomaly_score() == pytest.approx(0.9)


def test_state_accepts_either_naming(metadata: WellMetadata) -> None:
    well = Well(metadata)
    well.update({"timestamp": pd.Timestamp("2014-02-01"), "oil": 123.0})
    assert well.state.oil == 123.0
    assert well.state.timestamp == pd.Timestamp("2014-02-01")


def test_metadata_roles() -> None:
    both = WellMetadata(well_id="15/9-F-5", well_types="OP, WI")
    assert both.is_producer and both.is_injector
    producer = WellMetadata(well_id="15/9-F-12", well_types="OP")
    assert producer.is_producer and not producer.is_injector


def test_state_ignores_unparseable_numbers(metadata: WellMetadata) -> None:
    well = Well(metadata)
    well.update(_tick(0, **{"BORE_OIL_VOL": "not a number"}))
    assert well.state.oil is None
    assert math.isnan(well.water_cut())


# ==========================================================================
# Asset rollup
# ==========================================================================


def _asset() -> Asset:
    return Asset(
        "SYN",
        [
            Well(WellMetadata(well_id="BIG", well_types="OP")),
            Well(WellMetadata(well_id="SMALL", well_types="OP")),
        ],
    )


def test_asset_routes_ticks_by_well() -> None:
    asset = _asset()
    asset.update({**_tick(0), WELL: "BIG"})
    asset.update({**_tick(0), WELL: "SMALL", "BORE_OIL_VOL": 10.0})
    assert asset["BIG"].state.oil == 400.0
    assert asset["SMALL"].state.oil == 10.0


def test_asset_rejects_unknown_wells() -> None:
    asset = _asset()
    with pytest.raises(KeyError, match="unknown well"):
        asset.update({**_tick(0), WELL: "NOT-A-WELL"})


def test_asset_requires_a_well_id() -> None:
    asset = _asset()
    tick = _tick(0)
    del tick[WELL]
    with pytest.raises(KeyError, match="cannot route"):
        asset.update(tick)


def test_asset_health_is_production_weighted() -> None:
    """A 1.5%-of-field well must not outweigh a 46% one."""
    asset = _asset()
    # BIG produces 40x more but is watered out; SMALL is pristine.
    asset.update({**_tick(0), WELL: "BIG", "BORE_OIL_VOL": 4000.0,
                  "BORE_WAT_VOL": 40_000.0})
    asset.update({**_tick(0), WELL: "SMALL", "BORE_OIL_VOL": 100.0,
                  "BORE_WAT_VOL": 10.0})
    health = asset.health()

    assert 0.0 <= health.index <= 100.0
    assert health.n_wells == 2
    assert health.worst_well == "BIG"
    assert health.weights["BIG"] > health.weights["SMALL"]
    # Weighted toward the big sick well, so below the plain mean of the two.
    plain_mean = (asset["BIG"].health().index + asset["SMALL"].health().index) / 2
    assert health.index < plain_mean


def test_asset_health_bounded_when_all_shut_in() -> None:
    asset = _asset()
    for well_id in ("BIG", "SMALL"):
        asset.update({**_tick(0), WELL: well_id, "BORE_OIL_VOL": 0.0,
                      "ON_STREAM_HRS": 0.0})
    health = asset.health()
    assert 0.0 <= health.index <= 100.0
    assert health.counts[RED] == 2


def test_asset_snapshot_has_one_row_per_well() -> None:
    asset = _asset()
    asset.update({**_tick(0), WELL: "BIG"})
    asset.update({**_tick(0), WELL: "SMALL"})
    snapshot = asset.snapshot()
    assert len(snapshot) == 2
    assert {"well_id", "health_index", "status", "water_cut", "gor"} <= set(
        snapshot.columns
    )
