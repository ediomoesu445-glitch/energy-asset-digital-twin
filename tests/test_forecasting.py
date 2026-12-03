"""Forecasting tests.

The two that matter most are structural rather than numerical:

* every rolling-origin fold trains strictly before it forecasts, and
* a recursive multi-step forecast is bit-identical whether the hold-out target
  is present or blanked to NaN, which is proof the model cannot be reading it.

Fixtures are fabricated, per the CLAUDE.md rule on keeping real records out of
the repository.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.production import (
    FORECAST_DRIVERS,
    LEAKAGE_COLUMNS,
    assert_no_leakage,
    build_production_features,
)
from src.forecasting.arps import ArpsForecaster, arps_rate, fit_arps
from src.forecasting.base import DATE, TARGET, WELL, NotFittedError, Regime
from src.forecasting.baselines import LastValueForecaster, PersistenceForecaster
from src.forecasting.evaluate import (
    blank_target,
    comparison_table,
    mae,
    r2,
    rmse,
    rolling_origin_folds,
    skill_score,
)
from src.forecasting.registry import (
    Manifest,
    read_manifest,
    well_slug,
    write_manifest,
)
from src.forecasting.xgb import RecursiveFeatureBuilder, XGBForecaster

ROOT = Path(__file__).resolve().parents[1]

N_DAYS = 500


@pytest.fixture
def synthetic_well() -> pd.DataFrame:
    """One fabricated well on a hyperbolic decline with noise and shut-ins."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2012-01-01", periods=N_DAYS, freq="D")
    t = np.arange(N_DAYS, dtype=float)
    rate = arps_rate(t, qi=1200.0, di=0.004, b=0.6)
    noise = rng.normal(1.0, 0.05, N_DAYS)
    oil = np.clip(rate * noise, 0.0, None)

    hours = np.full(N_DAYS, 24.0)
    hours[120:126] = 0.0  # a shut-in
    hours[300:303] = 12.0  # partial days
    oil = oil * (hours / 24.0)

    return pd.DataFrame(
        {
            DATE: dates,
            WELL: "SYN-1",
            TARGET: oil,
            "BORE_GAS_VOL": oil * 110.0,
            "BORE_WAT_VOL": np.linspace(5, 900, N_DAYS),
            "BORE_WI_VOL": np.zeros(N_DAYS),
            "ON_STREAM_HRS": hours,
            "AVG_DOWNHOLE_PRESSURE": np.linspace(250, 170, N_DAYS),
            "AVG_DOWNHOLE_TEMPERATURE": np.full(N_DAYS, 104.0),
            "AVG_CHOKE_SIZE_P": np.full(N_DAYS, 55.0),
            "AVG_WHP_P": np.linspace(70, 28, N_DAYS),
            "AVG_WHT_P": np.full(N_DAYS, 62.0),
            "AVG_ANNULUS_PRESS": np.full(N_DAYS, 11.0),
        }
    )


@pytest.fixture
def features(synthetic_well: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    return build_production_features(synthetic_well)


# ==========================================================================
# Arps
# ==========================================================================


def test_arps_recovers_exponential_parameters() -> None:
    """A clean exponential decline must come back with its own qi and Di."""
    t = np.arange(400, dtype=float)
    q = 900.0 * np.exp(-0.0035 * t)
    qi, di, b, rmse_fit = fit_arps(t, q, kind="exponential")
    assert qi == pytest.approx(900.0, rel=1e-3)
    assert di == pytest.approx(0.0035, rel=1e-3)
    assert b == 0.0
    assert rmse_fit < 1e-3


def test_arps_recovers_hyperbolic_parameters() -> None:
    t = np.arange(400, dtype=float)
    q = arps_rate(t, qi=1500.0, di=0.006, b=0.7)
    qi, di, b, _ = fit_arps(t, q, kind="hyperbolic")
    assert qi == pytest.approx(1500.0, rel=0.02)
    assert di == pytest.approx(0.006, rel=0.05)
    assert b == pytest.approx(0.7, abs=0.05)


def test_arps_zero_b_is_the_exponential_limit() -> None:
    t = np.arange(50, dtype=float)
    np.testing.assert_allclose(
        arps_rate(t, 1000.0, 0.01, 0.0), 1000.0 * np.exp(-0.01 * t), rtol=1e-9
    )


def test_arps_harmonic_form() -> None:
    t = np.arange(50, dtype=float)
    np.testing.assert_allclose(
        arps_rate(t, 800.0, 0.02, 1.0), 800.0 / (1.0 + 0.02 * t), rtol=1e-9
    )


def test_arps_auto_picks_the_best_family() -> None:
    t = np.arange(300, dtype=float)
    q = 700.0 * np.exp(-0.004 * t)
    _, _, _, rmse_auto = fit_arps(t, q, kind="auto")
    _, _, _, rmse_harmonic = fit_arps(t, q, kind="harmonic")
    assert rmse_auto <= rmse_harmonic


def test_arps_needs_enough_points() -> None:
    with pytest.raises(ValueError, match="at least 3 points"):
        fit_arps(np.array([0.0, 1.0]), np.array([10.0, 9.0]))


def test_arps_forecaster_declines(synthetic_well: pd.DataFrame) -> None:
    model = ArpsForecaster("auto").fit(synthetic_well.iloc[:400])
    future = synthetic_well.iloc[400:]
    predicted = model.forecast(len(future), future)
    assert len(predicted) == len(future)
    assert np.all(predicted >= 0)
    assert predicted[-1] < predicted[0], "a decline curve must decline"


def test_forecaster_requires_fitting(synthetic_well: pd.DataFrame) -> None:
    with pytest.raises(NotFittedError):
        ArpsForecaster().predict_one_step(synthetic_well)


# ==========================================================================
# Rolling-origin folds: the chronology guarantee
# ==========================================================================


def test_every_fold_trains_strictly_before_it_forecasts(
    synthetic_well: pd.DataFrame,
) -> None:
    """The headline guarantee for multi-step evaluation."""
    split_date = synthetic_well[DATE].iloc[400]
    folds = rolling_origin_folds(
        synthetic_well, split_date=split_date, horizon=30, step=10
    )
    assert folds, "expected at least one fold"
    for fold in folds:
        assert fold.train[DATE].max() < fold.future[DATE].min()
        assert fold.is_chronological()
        assert fold.future[DATE].min() >= fold.origin


def test_folds_expand_and_advance(synthetic_well: pd.DataFrame) -> None:
    split_date = synthetic_well[DATE].iloc[400]
    folds = rolling_origin_folds(
        synthetic_well, split_date=split_date, horizon=30, step=10
    )
    sizes = [len(f.train) for f in folds]
    origins = [f.origin for f in folds]
    assert sizes == sorted(sizes), "training window must expand"
    assert origins == sorted(origins), "origins must advance"
    assert all(len(f.future) == 30 for f in folds)


def test_folds_respect_the_horizon(synthetic_well: pd.DataFrame) -> None:
    """No fold may run past the end of the data with a short horizon."""
    split_date = synthetic_well[DATE].iloc[400]
    folds = rolling_origin_folds(
        synthetic_well, split_date=split_date, horizon=90, step=10
    )
    for fold in folds:
        assert len(fold.future) == 90


def test_blank_target_removes_the_truth(synthetic_well: pd.DataFrame) -> None:
    blanked = blank_target(synthetic_well)
    assert blanked[TARGET].isna().all()
    assert not synthetic_well[TARGET].isna().all(), "the original must be untouched"


# ==========================================================================
# Recursive multi-step cannot see the hold-out
# ==========================================================================


def test_xgboost_forecast_ignores_holdout_target(features) -> None:
    """Bit-identical with and without the truth present: proof of no peeking."""
    frame, feature_names = features
    train, future = frame.iloc[:400], frame.iloc[400:460]

    model = XGBForecaster(feature_names, n_estimators=40).fit(train)
    with_truth = model.forecast(len(future), future)
    without_truth = model.forecast(len(future), blank_target(future))

    np.testing.assert_array_equal(with_truth, without_truth)


def test_xgboost_forecast_is_deterministic(features) -> None:
    frame, feature_names = features
    train, future = frame.iloc[:400], frame.iloc[400:430]
    model = XGBForecaster(feature_names, n_estimators=40).fit(train)
    np.testing.assert_array_equal(
        model.forecast(len(future), future), model.forecast(len(future), future)
    )


def test_recursive_builder_uses_only_past_values() -> None:
    """Lag n reads history[-n]; a shifted window covers the last w entries."""
    builder = RecursiveFeatureBuilder(
        [f"{TARGET}_lag1", f"{TARGET}_lag3", f"{TARGET}_roll3_mean", "ON_STREAM_HRS"],
        pd.Series({"ON_STREAM_HRS": 24.0}),
    )
    row = builder.row([10.0, 20.0, 30.0, 40.0])
    assert row[0] == 40.0  # lag1 -> most recent
    assert row[1] == 20.0  # lag3
    assert row[2] == pytest.approx(30.0)  # mean(20, 30, 40)
    assert row[3] == 24.0  # frozen driver


def test_recursive_builder_reports_lookback() -> None:
    builder = RecursiveFeatureBuilder(
        [f"{TARGET}_lag2", f"{TARGET}_roll30_std"], pd.Series(dtype=float)
    )
    assert builder.max_lookback == 30


@pytest.mark.slow
def test_lstm_forecast_ignores_holdout_target(synthetic_well: pd.DataFrame) -> None:
    from src.forecasting.lstm import LSTMForecaster

    train = synthetic_well.iloc[:400]
    future = synthetic_well.iloc[400:430]
    model = LSTMForecaster(
        list(FORECAST_DRIVERS), window=10, units=8, epochs=2, patience=1
    ).fit(train)
    np.testing.assert_array_equal(
        model.forecast(len(future), future),
        model.forecast(len(future), blank_target(future)),
    )


# ==========================================================================
# Leakage on the exact matrix each model receives
# ==========================================================================


def test_model_feature_matrix_carries_no_leakage(features) -> None:
    _, feature_names = features
    assert_no_leakage(feature_names)
    for banned in LEAKAGE_COLUMNS:
        assert not any(
            name == banned or name.startswith(f"{banned}_") for name in feature_names
        )


def test_xgboost_refuses_leaking_features(features) -> None:
    """The model re-checks its own inputs rather than trusting the caller."""
    frame, feature_names = features
    from src.features.production import LeakageError

    poisoned = [*feature_names, "BORE_GAS_VOL"]
    with pytest.raises(LeakageError):
        XGBForecaster(poisoned, n_estimators=5).fit(frame.iloc[:200])


# ==========================================================================
# Metrics
# ==========================================================================


def test_metrics_match_hand_computed_values() -> None:
    y_true = np.array([10.0, 20.0, 30.0, 40.0])
    y_pred = np.array([12.0, 18.0, 33.0, 36.0])
    # errors: +2, -2, +3, -4
    assert mae(y_true, y_pred) == pytest.approx((2 + 2 + 3 + 4) / 4)
    assert rmse(y_true, y_pred) == pytest.approx(np.sqrt((4 + 4 + 9 + 16) / 4))
    ss_res, ss_tot = 33.0, np.sum((y_true - y_true.mean()) ** 2)
    assert r2(y_true, y_pred) == pytest.approx(1 - ss_res / ss_tot)


def test_metrics_ignore_nan_pairs() -> None:
    y_true = np.array([10.0, np.nan, 30.0])
    y_pred = np.array([12.0, 20.0, np.nan])
    assert mae(y_true, y_pred) == pytest.approx(2.0)


def test_perfect_prediction_scores_one() -> None:
    y = np.array([1.0, 5.0, 9.0])
    assert r2(y, y) == pytest.approx(1.0)
    assert rmse(y, y) == pytest.approx(0.0)


def test_skill_score_semantics() -> None:
    y_true = np.array([10.0, 20.0, 30.0])
    baseline = np.array([12.0, 18.0, 33.0])
    assert skill_score(y_true, baseline, baseline) == pytest.approx(0.0)
    assert skill_score(y_true, y_true, baseline) == pytest.approx(1.0)
    worse = baseline + 10.0
    assert skill_score(y_true, worse, baseline) < 0.0


def test_r2_is_nan_on_constant_truth() -> None:
    assert np.isnan(r2(np.array([5.0, 5.0, 5.0]), np.array([4.0, 5.0, 6.0])))


def test_comparison_table_ranks_by_rmse() -> None:
    predictions = pd.DataFrame(
        {
            "model": ["good"] * 3 + ["bad"] * 3,
            "regime": "one_step",
            DATE: list(pd.date_range("2015-01-01", periods=3)) * 2,
            "y_true": [10.0, 20.0, 30.0] * 2,
            "y_pred": [10.0, 20.0, 31.0, 50.0, 60.0, 70.0],
        }
    )
    table = comparison_table(predictions, baseline="bad")
    assert list(table["model"]) == ["good", "bad"]
    assert table.iloc[0]["skill_vs_bad"] > 0.9


# ==========================================================================
# Baselines
# ==========================================================================


def test_persistence_repeats_the_previous_day(features) -> None:
    frame, _ = features
    train, test = frame.iloc[:400], frame.iloc[400:]
    model = PersistenceForecaster().fit(train)
    predicted = model.predict_one_step(test)
    np.testing.assert_allclose(
        predicted, test[f"{TARGET}_lag1"].to_numpy(float), rtol=1e-9
    )


def test_last_value_holds_flat(synthetic_well: pd.DataFrame) -> None:
    model = LastValueForecaster().fit(synthetic_well.iloc[:400])
    predicted = model.forecast(20)
    assert len(np.unique(predicted)) == 1


def test_baselines_declare_their_regimes() -> None:
    assert PersistenceForecaster().supports(Regime.ONE_STEP)
    assert not PersistenceForecaster().supports(Regime.MULTI_STEP)
    assert LastValueForecaster().supports(Regime.MULTI_STEP)
    assert not LastValueForecaster().supports(Regime.ONE_STEP)


# ==========================================================================
# Registry
# ==========================================================================


@pytest.mark.parametrize(
    ("well_id", "expected"),
    [
        ("15/9-F-12", "15_9-F-12"),
        ("15/9-F-15 D", "15_9-F-15_D"),
        ("15/9-F-1 C", "15_9-F-1_C"),
    ],
)
def test_well_slug_is_filesystem_safe(well_id: str, expected: str) -> None:
    slug = well_slug(well_id)
    assert slug == expected
    assert "/" not in slug and " " not in slug


def test_manifest_round_trips(tmp_path) -> None:
    manifest = Manifest(
        well_id="15/9-F-12",
        target=TARGET,
        split_date="2015-01-16",
        n_train=2445,
        n_test=611,
        features=["ON_STREAM_HRS", f"{TARGET}_lag1"],
        best_one_step="xgboost",
        best_multi_step="arps",
        metrics={"one_step": {"xgboost": {"R2": 0.94}}},
    )
    write_manifest(tmp_path, manifest)
    loaded = read_manifest(tmp_path)

    assert loaded["well_id"] == "15/9-F-12"
    assert loaded["best_one_step"] == "xgboost"
    assert loaded["features"] == ["ON_STREAM_HRS", f"{TARGET}_lag1"]
    assert loaded["written_at"]


def test_manifest_records_no_leakage_in_features(tmp_path, features) -> None:
    _, feature_names = features
    write_manifest(
        tmp_path,
        Manifest(
            well_id="SYN-1",
            target=TARGET,
            split_date="2013-01-01",
            n_train=400,
            n_test=100,
            features=feature_names,
        ),
    )
    assert_no_leakage(read_manifest(tmp_path)["features"])


def test_missing_manifest_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        read_manifest(tmp_path)


# ==========================================================================
# The README's numbers must match the manifests they came from
# ==========================================================================
#
# Prose does not refresh itself. Twice in this project the README went on
# asserting results that a re-run had already replaced - four anomaly events
# after there were seven, one fitted well after there were five. Both were
# caught by hand, which is not a control.


def _manifests() -> dict[str, dict]:
    import json

    out = {}
    for path in sorted((ROOT / "models").glob("*/manifest.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        out[payload["well_id"]] = payload
    return out


def _readme_forecast_rows() -> list[dict]:
    """Parse the README's per-well forecasting tables.

    Rows look like:
      | 15/9-F-12 | 2445 / 611 | 0.880 | XGBoost | 0.939 | **+0.489** |
      | 15/9-F-12 | 0.635 | XGBoost | 0.637 | **+0.007** |
    """
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    rows = []
    for line in text.splitlines():
        if not line.startswith("| 15/9-F-"):
            continue
        cells = [c.strip().strip("*") for c in line.strip("|").split("|")]
        rows.append(cells)
    return rows


def _num(cell: str) -> float:
    return float(cell.replace("−", "-").replace("+", "").strip())


def _model_name(cell: str) -> str:
    """Model name from a table cell, dropping any annotation.

    A row may carry a caveat - "LSTM *(loses to baseline)*" on 15/9-F-11,
    where nothing beat persistence - and the figures still have to be
    attributable to a named model so they can be checked.
    """
    import re

    return re.sub(r"[*_(].*$", "", cell).strip().lower()


@pytest.mark.skipif(
    not (ROOT / "models").glob("*/manifest.json"), reason="no manifests on disk"
)
def test_readme_lists_every_fitted_well() -> None:
    manifests = _manifests()
    if not manifests:
        pytest.skip("no fitted models on disk")
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for well_id in manifests:
        if well_id == "15/9-F-9 A":
            continue  # the drilling well has no forecaster
        assert well_id in text, f"{well_id} is fitted but absent from the README"


def test_readme_one_step_numbers_match_the_manifests() -> None:
    """Every R2 and skill figure in the one-step table must come from a
    manifest, to the precision the README prints."""
    manifests = _manifests()
    rows = [r for r in _readme_forecast_rows() if len(r) == 6]
    if not manifests or not rows:
        pytest.skip("no manifests or no six-column table on disk")

    for cells in rows:
        well, _split, pers_r2, model, r2, skill = cells
        manifest = manifests.get(well)
        assert manifest is not None, f"README lists {well} with no manifest"
        one = manifest["metrics"]["one_step"]

        assert one["persistence"]["R2"] == pytest.approx(_num(pers_r2), abs=5e-4), (
            f"{well}: README persistence R2 {pers_r2} != manifest"
        )
        key = _model_name(model)
        assert key in one, f"{well}: README names {model!r}, absent from manifest"
        assert one[key]["R2"] == pytest.approx(_num(r2), abs=5e-4), (
            f"{well}: README R2 {r2} != manifest {one[key]['R2']}"
        )
        assert one[key]["skill_vs_persistence"] == pytest.approx(
            _num(skill), abs=5e-4
        ), f"{well}: README skill {skill} != manifest"


def test_readme_multi_step_numbers_match_the_manifests() -> None:
    manifests = _manifests()
    rows = [r for r in _readme_forecast_rows() if len(r) == 5]
    if not manifests or not rows:
        pytest.skip("no manifests or no five-column table on disk")

    for cells in rows:
        well, flat_r2, model, r2, skill = cells
        manifest = manifests.get(well)
        assert manifest is not None, f"README lists {well} with no manifest"
        multi = manifest["metrics"]["multi_step"]

        assert multi["last_value"]["R2"] == pytest.approx(_num(flat_r2), abs=5e-4), (
            f"{well}: README flat-line R2 {flat_r2} != manifest"
        )
        key = _model_name(model)
        assert key in multi, f"{well}: README names {model!r}, absent from manifest"
        assert multi[key]["R2"] == pytest.approx(_num(r2), abs=5e-4), (
            f"{well}: README multi-step R2 {r2} != manifest {multi[key]['R2']}"
        )
        assert multi[key]["skill_vs_last_value"] == pytest.approx(
            _num(skill), abs=5e-4
        ), f"{well}: README skill {skill} != manifest"


def test_readme_event_count_matches_the_saved_events() -> None:
    """The other thing that went stale: the README claimed four anomaly
    events for three commits after a re-run produced seven."""
    import csv
    import re

    events = ROOT / "models" / "15_9-F-9_A" / "anomaly" / "events.csv"
    if not events.is_file():
        pytest.skip("no anomaly events on disk")
    with events.open(encoding="utf-8") as handle:
        n_events = sum(1 for _ in csv.DictReader(handle))

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    claims = re.findall(r"(\w+)\s+events survive", text)
    assert claims, "README must state how many anomaly events survive"
    words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
             "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
    claimed = words.get(claims[0].lower())
    assert claimed is not None, f"unparsed event count {claims[0]!r}"
    assert claimed == n_events, (
        f"README claims {claimed} events, events.csv has {n_events}"
    )


def test_best_model_requires_positive_skill() -> None:
    """A model that loses to the baseline is not the best model.

    Ranking by skill alone returned a winner even when everything was worse
    than doing nothing - 15/9-F-11's LSTM at -0.303 was recorded as
    best_one_step, which reads as an endorsement.
    """
    import pandas as pd

    from src.forecasting.pipeline import _best

    losing = pd.DataFrame(
        {
            "model": ["persistence", "lstm", "xgboost"],
            "skill_vs_persistence": [0.0, -0.303, -4.07],
        }
    )
    assert _best(losing, "persistence") is None

    winning = pd.DataFrame(
        {
            "model": ["persistence", "lstm", "xgboost"],
            "skill_vs_persistence": [0.0, -0.303, 0.717],
        }
    )
    assert _best(winning, "persistence") == "xgboost"


def test_manifests_never_name_a_losing_best_model() -> None:
    """Guards the committed artefacts, not just the function."""
    manifests = _manifests()
    if not manifests:
        pytest.skip("no fitted models on disk")
    for well, manifest in manifests.items():
        for regime, baseline in (
            ("one_step", "persistence"),
            ("multi_step", "last_value"),
        ):
            best = manifest.get(f"best_{regime}")
            if best is None:
                continue
            skill = manifest["metrics"][regime][best][f"skill_vs_{baseline}"]
            assert skill > 0, (
                f"{well}: manifest names {best!r} as best_{regime} "
                f"with skill {skill}"
            )


# ==========================================================================
# The recursive forecast must not run away
# ==========================================================================
#
# The LSTM predicts a *change* in log space, so the multi-step forecast
# accumulates its own output. Any small positive bias compounds over the
# horizon, and the inflated value is fed back as the target channel, pushing
# the network further outside its training distribution and enlarging the next
# step. Unbounded, this reached RMSE 3.49e9 on 15/9-F-1 C.


def _fit_lstm(frame: pd.DataFrame, **kwargs):
    from src.forecasting.lstm import LSTMForecaster

    model = LSTMForecaster(
        ["ON_STREAM_HRS", "AVG_DOWNHOLE_PRESSURE"],
        window=10,
        units=8,
        epochs=3,
        patience=2,
        **kwargs,
    )
    return model.fit(frame)


def test_fit_records_the_bounding_envelope(synthetic_well: pd.DataFrame) -> None:
    model = _fit_lstm(synthetic_well)
    low, high = model._delta_bounds
    assert low < high, "delta bounds must bracket the training moves"
    assert model._log_ceiling == pytest.approx(
        float(np.log1p(synthetic_well[TARGET].clip(lower=0).max()))
    ), "the ceiling is the highest rate the well ever produced"


def test_recursive_forecast_stays_within_the_training_envelope(
    synthetic_well: pd.DataFrame,
) -> None:
    """The regression this fixes: a 90-step recursion must stay finite and
    physical, not reach 1e9."""
    model = _fit_lstm(synthetic_well)
    forecast = model.forecast(90)

    assert len(forecast) == 90
    assert np.isfinite(forecast).all(), "forecast must not diverge to inf/nan"
    assert (forecast >= 0).all(), "a negative oil rate is not physical"

    ceiling = float(synthetic_well[TARGET].clip(lower=0).max())
    assert forecast.max() <= ceiling * 1.01, (
        f"forecast peaked at {forecast.max():.1f} above the well's historical "
        f"maximum of {ceiling:.1f}; for a declining well that is never right"
    )


def test_a_relentlessly_positive_delta_cannot_explode(
    synthetic_well: pd.DataFrame, monkeypatch
) -> None:
    """Force the pathological case directly.

    A model that always predicts a large positive change is exactly the
    failure mode seen on the short-history wells. Before the envelope this
    compounded to ~exp(90 x delta); now it saturates at the ceiling.
    """
    model = _fit_lstm(synthetic_well)

    class AlwaysUp:
        def predict(self, *_args, **_kwargs):
            return np.array([[50.0]])  # far beyond any scaled delta seen in training

    monkeypatch.setattr(model, "model_", AlwaysUp())
    forecast = model.forecast(90)

    ceiling = float(synthetic_well[TARGET].clip(lower=0).max())
    assert np.isfinite(forecast).all()
    assert forecast.max() <= ceiling * 1.01, (
        f"a runaway model reached {forecast.max():.3g}; the envelope did not hold"
    )


def test_a_relentlessly_negative_delta_floors_at_zero(
    synthetic_well: pd.DataFrame, monkeypatch
) -> None:
    model = _fit_lstm(synthetic_well)

    class AlwaysDown:
        def predict(self, *_args, **_kwargs):
            return np.array([[-50.0]])

    monkeypatch.setattr(model, "model_", AlwaysDown())
    forecast = model.forecast(60)
    assert np.isfinite(forecast).all()
    assert (forecast >= 0).all()
    assert forecast[-1] == pytest.approx(0.0, abs=1e-6), "should settle at zero, not go negative"


def test_single_step_moves_are_capped_to_observed_behaviour(
    synthetic_well: pd.DataFrame,
) -> None:
    """One recursive step cannot move further than this well ever moved in a
    day, which is what stops the first step leaving the distribution."""
    model = _fit_lstm(synthetic_well)
    low, high = model._delta_bounds
    log_target = np.log1p(synthetic_well[TARGET].clip(lower=0).to_numpy(float))
    observed = np.diff(log_target, prepend=log_target[0])
    assert low >= observed.min() - 1e-9
    assert high <= observed.max() + 1e-9


def test_one_step_prediction_is_unaffected_by_the_envelope(
    synthetic_well: pd.DataFrame,
) -> None:
    """The bounds belong to the recursion only. One-step-ahead is anchored on
    observed truth every time and never accumulates, so it must not be
    clipped."""
    model = _fit_lstm(synthetic_well)
    predicted = model.predict_one_step(synthetic_well)
    assert len(predicted) == len(synthetic_well)
    assert np.isfinite(predicted).all()
    assert (predicted >= 0).all()


# ==========================================================================
# Prophet only fits a yearly term when the history can identify one
# ==========================================================================


def _series(span_days: int) -> pd.DataFrame:
    """A declining well spanning ``span_days`` calendar days.

    Span, not row count: ``max(ds) - min(ds)`` is what Prophet's threshold is
    expressed in, and n daily rows span n-1 days.
    """
    index = pd.date_range("2014-04-07", periods=span_days + 1, freq="D")
    rate = arps_rate(np.arange(span_days + 1, dtype=float), qi=900.0, di=0.002, b=0.5)
    return pd.DataFrame({DATE: index, TARGET: rate, WELL: "SYN-A"})


@pytest.mark.parametrize(
    ("span_days", "expected"),
    [
        (596, False),  # 15/9-F-1 C's actual training span
        (729, False),  # one day short of Prophet's threshold
        (730, True),  # exactly at it
        (934, True),  # 15/9-F-11
        (2529, True),  # 15/9-F-12 and F-14
    ],
)
def test_yearly_term_follows_the_training_span(span_days: int, expected: bool) -> None:
    from src.forecasting.prophet_model import ProphetForecaster

    model = ProphetForecaster().fit(_series(span_days))
    assert model.train_span_days_ == span_days
    assert model.yearly_used_ is expected, (
        f"{span_days}-day span: yearly_used_={model.yearly_used_}, expected {expected}"
    )


def test_explicit_setting_overrides_the_span_rule() -> None:
    """A caller who insists gets what they asked for, either way."""
    from src.forecasting.prophet_model import ProphetForecaster

    forced_on = ProphetForecaster(yearly_seasonality=True).fit(_series(400))
    assert forced_on.yearly_used_ is True

    forced_off = ProphetForecaster(yearly_seasonality=False).fit(_series(1200))
    assert forced_off.yearly_used_ is False


def test_threshold_is_configurable() -> None:
    from src.forecasting.prophet_model import YEARLY_MIN_DAYS, ProphetForecaster

    assert YEARLY_MIN_DAYS == 730
    model = ProphetForecaster(yearly_min_days=300).fit(_series(400))
    assert model.yearly_used_ is True


def test_short_history_still_forecasts(_no_prophet_warning=None) -> None:
    """Disabling the yearly term must not break prediction."""
    from src.forecasting.prophet_model import ProphetForecaster

    frame = _series(596)
    model = ProphetForecaster().fit(frame)
    assert model.yearly_used_ is False
    predicted = model.forecast(90, frame.head(90))
    assert len(predicted) == 90
    assert np.isfinite(predicted).all()
    assert (predicted >= 0).all()


def test_no_under_identified_warning_on_a_short_series(recwarn) -> None:
    """Prophet warns when a yearly term is asked for below ~730 days.

    That warning fired on every 15/9-F-1 C fold before this rule existed.
    """
    import warnings

    from src.forecasting.prophet_model import ProphetForecaster

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ProphetForecaster().fit(_series(596))
    messages = " ".join(str(w.message) for w in caught)
    assert "yearly seasonality" not in messages.lower(), messages
