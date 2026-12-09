"""Fit, evaluate and persist the model set for one well, or for every producer.

``run_well`` is the unit of work and takes any ``well_id``; ``run_all_producers``
loops it. Nothing about it is specific to 15/9-F-12.

Two wellbores are excluded by name and for stated reasons rather than being
silently skipped: 15/9-F-4 has zero non-null ``BORE_OIL_VOL`` across 3,327 days
(it is a pure water injector) and 15/9-F-5 has 160 producing days before it was
converted to injection. Neither has an oil series to forecast.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import Settings, load_settings
from src.features.production import (
    FORECAST_DRIVERS,
    build_production_features,
)
from src.features.splits import chronological_split
from src.forecasting.arima import ArimaForecaster, select_order
from src.forecasting.arps import ArpsForecaster
from src.forecasting.base import DATE, TARGET, WELL, Forecaster
from src.forecasting.baselines import LastValueForecaster, PersistenceForecaster
from src.forecasting.evaluate import (
    comparison_table,
    evaluate_multi_step,
    evaluate_one_step,
    horizon_curve,
)
from src.forecasting.lstm import LSTMForecaster
from src.forecasting.plots import plot_actual_vs_predicted
from src.forecasting.prophet_model import ProphetForecaster
from src.forecasting.registry import (
    Manifest,
    library_versions,
    model_dir,
    table_to_metrics,
    well_slug,
    write_manifest,
)
from src.forecasting.xgb import XGBForecaster
from src.ingestion.production import load_daily_production

#: Wellbores with an oil series worth forecasting.
PRODUCER_WELLS: tuple[str, ...] = (
    "15/9-F-12",
    "15/9-F-14",
    "15/9-F-11",
    "15/9-F-15 D",
    "15/9-F-1 C",
)

#: Excluded, with the reason kept next to the exclusion.
EXCLUDED_WELLS: dict[str, str] = {
    "15/9-F-4": "pure water injector: 0 non-null BORE_OIL_VOL across 3,327 days",
    "15/9-F-5": "converted to injection: only 160 producing days",
}

ON_STREAM = "ON_STREAM_HRS"


@dataclass
class WellRun:
    """Everything one well's run produced."""

    well_id: str
    features: list[str]
    split_date: pd.Timestamp
    n_train: int
    n_test: int
    one_step: pd.DataFrame = field(default_factory=pd.DataFrame)
    multi_step: pd.DataFrame = field(default_factory=pd.DataFrame)
    one_step_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    multi_step_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    horizon_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    best_one_step: str | None = None
    best_multi_step: str | None = None
    model_directory: Path | None = None
    figure: Path | None = None


def load_well_frame(
    well_id: str,
    settings: Settings | None = None,
    *,
    daily: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Feature matrix for one wellbore.

    Args:
        daily: Pre-loaded production frame, so a loop over wells reads the
            workbook once rather than once per well.
    """
    settings = settings or load_settings()
    if daily is None:
        daily = load_daily_production(settings)
    well = daily[daily[WELL] == well_id].copy()
    if well.empty:
        raise ValueError(
            f"No rows for well {well_id!r}. Known wells: "
            f"{sorted(daily[WELL].dropna().unique())}"
        )
    return build_production_features(well)


def build_one_step_models(features: list[str]) -> dict[str, Forecaster]:
    """Fresh, unfitted models for the one-step regime."""
    return {
        "persistence": PersistenceForecaster(),
        "arps": ArpsForecaster("auto"),
        "prophet": ProphetForecaster(),
        "xgboost": XGBForecaster(features),
        "lstm": LSTMForecaster(list(FORECAST_DRIVERS)),
    }


def build_multi_step_factories(
    features: list[str],
    *,
    arima_order: tuple[int, int, int],
) -> dict[str, Callable[[], Forecaster]]:
    """Factories, because each rolling origin needs a freshly fitted model."""
    return {
        "last_value": LastValueForecaster,
        "arps": lambda: ArpsForecaster("auto"),
        "arima": lambda: ArimaForecaster(arima_order),
        "prophet": ProphetForecaster,
        "xgboost": lambda: XGBForecaster(features),
        "lstm": lambda: LSTMForecaster(list(FORECAST_DRIVERS)),
    }


def _producing_mask(predictions: pd.DataFrame, frame: pd.DataFrame) -> pd.Series | None:
    """Map each prediction row to whether that day was on stream."""
    if predictions.empty or ON_STREAM not in frame.columns:
        return None
    lookup = (
        frame.set_index(DATE)[ON_STREAM].groupby(level=0).max().gt(0.0).to_dict()
    )
    return predictions[DATE].map(lookup).fillna(value=False).astype(bool)


def _best(table: pd.DataFrame, baseline: str) -> str | None:
    """Best model that actually beats the baseline, or None if none does.

    The positive-skill requirement is the point. Ranking by skill alone
    returns a winner even when every candidate is worse than doing nothing -
    on 15/9-F-11 that was the LSTM at -0.303 skill, recorded in the manifest
    as ``best_one_step`` where a reader would reasonably take it as an
    endorsement. "No model beat persistence here" is a real answer and the
    artefact should be able to say it.
    """
    if table.empty:
        return None
    column = f"skill_vs_{baseline}"
    candidates = table[table["model"] != baseline]
    if candidates.empty or column not in candidates.columns:
        return None
    ranked = candidates.dropna(subset=[column]).sort_values(column, ascending=False)
    if ranked.empty or float(ranked.iloc[0][column]) <= 0:
        return None
    return str(ranked.iloc[0]["model"])


def run_well(
    well_id: str,
    *,
    settings: Settings | None = None,
    daily: pd.DataFrame | None = None,
    test_size: float = 0.2,
    horizon: int = 90,
    step: int = 30,
    include_multi_step: bool = True,
    save_models: bool = True,
    make_plot: bool = True,
    models_root: str | Path | None = None,
    figure_dir: str | Path | None = None,
) -> WellRun:
    """Fit every model for one wellbore and evaluate both regimes."""
    settings = settings or load_settings()
    frame, features = load_well_frame(well_id, settings, daily=daily)
    split = chronological_split(frame, test_size=test_size)
    train, test = split.train, split.test
    split_date = test[DATE].min()

    run = WellRun(
        well_id=well_id,
        features=features,
        split_date=split_date,
        n_train=len(train),
        n_test=len(test),
    )

    # -- one step ahead ---------------------------------------------------
    models = build_one_step_models(features)
    run.one_step = evaluate_one_step(models, train, test)
    run.one_step_table = comparison_table(
        run.one_step,
        baseline="persistence",
        producing_mask=_producing_mask(run.one_step, frame),
    )
    run.best_one_step = _best(run.one_step_table, "persistence")

    # -- multi step, rolling origin ---------------------------------------
    if include_multi_step:
        arima_order = select_order(train[TARGET])
        factories = build_multi_step_factories(features, arima_order=arima_order)
        run.multi_step = evaluate_multi_step(
            factories, frame, split_date=split_date, horizon=horizon, step=step
        )
        run.multi_step_table = comparison_table(
            run.multi_step,
            baseline="last_value",
            producing_mask=_producing_mask(run.multi_step, frame),
        )
        run.horizon_table = horizon_curve(run.multi_step)
        run.best_multi_step = _best(run.multi_step_table, "last_value")

    # -- persist ----------------------------------------------------------
    if save_models:
        directory = model_dir(well_id, settings, root=models_root)
        run.model_directory = directory
        for model in models.values():
            try:
                model.save(directory)
            except Exception:  # noqa: BLE001 - a model that cannot serialise is not fatal
                continue
        # Predictions are kept so a figure can be redrawn without refitting.
        # Never fatal: this is a convenience artefact, and a missing optional
        # parquet engine must not discard a run that took a quarter of an hour.
        for label, predictions in (("one_step", run.one_step), ("multi_step", run.multi_step)):
            if predictions is None or not len(predictions):
                continue
            try:
                predictions.to_parquet(directory / f"predictions_{label}.parquet")
            except Exception:  # noqa: BLE001 - fall back to a format with no deps
                predictions.to_csv(directory / f"predictions_{label}.csv", index=False)
        write_manifest(
            directory,
            Manifest(
                well_id=well_id,
                target=TARGET,
                split_date=str(split_date.date()),
                n_train=len(train),
                n_test=len(test),
                features=features,
                best_one_step=run.best_one_step,
                best_multi_step=run.best_multi_step,
                metrics={
                    "one_step": table_to_metrics(run.one_step_table),
                    "multi_step": table_to_metrics(run.multi_step_table),
                },
                versions=library_versions(),
            ),
        )

    if make_plot:
        base = Path(figure_dir) if figure_dir else settings.root / "notebooks" / "figs"
        run.figure = plot_actual_vs_predicted(
            well_id,
            run.one_step,
            run.multi_step,
            test,
            base / f"forecast_{well_slug(well_id)}.png",
            train_tail=train.tail(365),
        )

    return run


def run_all_producers(
    wells: tuple[str, ...] = PRODUCER_WELLS,
    *,
    settings: Settings | None = None,
    **kwargs,
) -> dict[str, WellRun]:
    """Run every producing wellbore, one model set each.

    The workbook is read once and shared, since it is the same file for all.
    """
    settings = settings or load_settings()
    daily = load_daily_production(settings)
    return {
        well_id: run_well(well_id, settings=settings, daily=daily, **kwargs)
        for well_id in wells
    }
