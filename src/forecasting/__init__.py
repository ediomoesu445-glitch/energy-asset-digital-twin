"""Per-well production forecasting: Arps DCA, ARIMA, Prophet, XGBoost, LSTM."""

from src.forecasting.arps import ArpsForecaster, arps_rate, fit_arps
from src.forecasting.base import (
    Forecaster,
    ForecastResult,
    NotFittedError,
    Regime,
    UnsupportedRegime,
)
from src.forecasting.baselines import LastValueForecaster, PersistenceForecaster
from src.forecasting.evaluate import (
    Fold,
    blank_target,
    comparison_table,
    evaluate_multi_step,
    evaluate_one_step,
    horizon_curve,
    mae,
    r2,
    rmse,
    rolling_origin_folds,
    skill_score,
)
from src.forecasting.pipeline import (
    EXCLUDED_WELLS,
    PRODUCER_WELLS,
    WellRun,
    run_all_producers,
    run_well,
)
from src.forecasting.registry import Manifest, model_dir, read_manifest, well_slug

__all__ = [
    "EXCLUDED_WELLS",
    "PRODUCER_WELLS",
    "ArpsForecaster",
    "Fold",
    "ForecastResult",
    "Forecaster",
    "LastValueForecaster",
    "Manifest",
    "NotFittedError",
    "PersistenceForecaster",
    "Regime",
    "UnsupportedRegime",
    "WellRun",
    "arps_rate",
    "blank_target",
    "comparison_table",
    "evaluate_multi_step",
    "evaluate_one_step",
    "fit_arps",
    "horizon_curve",
    "mae",
    "model_dir",
    "r2",
    "read_manifest",
    "rmse",
    "rolling_origin_folds",
    "run_all_producers",
    "run_well",
    "skill_score",
    "well_slug",
]
