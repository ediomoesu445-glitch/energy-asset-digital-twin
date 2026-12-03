"""Metrics, rolling-origin folds and the comparison table.

Two design choices carry most of the weight here.

**The hold-out target is blanked before any model sees it.**
:func:`evaluate_multi_step` hands each model a future frame whose target column
is all NaN, keeping the truth aside for scoring. A model that peeked would
produce NaNs rather than good numbers, so the guarantee is structural rather
than a matter of reviewer vigilance.

**Skill score sits beside R².** On a strongly autocorrelated daily series, raw
R² mostly measures autocorrelation: persistence scores 0.880 on 15/9-F-12
without modelling anything. Skill against the regime's naive baseline,

    skill = 1 - MSE_model / MSE_baseline

is the number that says whether a model earned its complexity. Zero means "no
better than naive"; negative means worse.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.forecasting.base import DATE, TARGET, Forecaster, ForecastResult, Regime

ON_STREAM = "ON_STREAM_HRS"


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------


def _clean(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    keep = ~(np.isnan(y_true) | np.isnan(y_pred))
    return y_true[keep], y_pred[keep]


def mae(y_true, y_pred) -> float:
    y_true, y_pred = _clean(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred))) if y_true.size else float("nan")


def rmse(y_true, y_pred) -> float:
    y_true, y_pred = _clean(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2))) if y_true.size else float("nan")


def r2(y_true, y_pred) -> float:
    """Coefficient of determination against the variance of ``y_true``."""
    y_true, y_pred = _clean(y_true, y_pred)
    if y_true.size < 2:
        return float("nan")
    denominator = float(np.sum((y_true - y_true.mean()) ** 2))
    if denominator == 0.0:
        return float("nan")
    return float(1.0 - np.sum((y_true - y_pred) ** 2) / denominator)


def skill_score(y_true, y_pred, y_baseline) -> float:
    """Fraction of the baseline's squared error removed. 0 = no better."""
    y_true_m, y_pred_m = _clean(y_true, y_pred)
    y_true_b, y_base_m = _clean(y_true, y_baseline)
    if y_true_m.size == 0 or y_true_b.size == 0:
        return float("nan")
    baseline_mse = float(np.mean((y_true_b - y_base_m) ** 2))
    if baseline_mse == 0.0:
        return float("nan")
    return float(1.0 - np.mean((y_true_m - y_pred_m) ** 2) / baseline_mse)


def metric_row(y_true, y_pred) -> dict[str, float]:
    return {"MAE": mae(y_true, y_pred), "RMSE": rmse(y_true, y_pred), "R2": r2(y_true, y_pred)}


# --------------------------------------------------------------------------
# Rolling origins
# --------------------------------------------------------------------------


@dataclass
class Fold:
    """One expanding-window origin and the horizon that follows it."""

    origin: pd.Timestamp
    train: pd.DataFrame
    future: pd.DataFrame

    def is_chronological(self, date_column: str = DATE) -> bool:
        return bool(self.train[date_column].max() < self.future[date_column].min())


def rolling_origin_folds(
    frame: pd.DataFrame,
    *,
    split_date: pd.Timestamp,
    horizon: int = 90,
    step: int = 30,
    date_column: str = DATE,
    min_train_rows: int = 60,
) -> list[Fold]:
    """Expanding-window folds across the hold-out period.

    Each fold trains on everything strictly before its origin and forecasts the
    next ``horizon`` rows starting at the origin, so
    ``max(train date) < min(future date)`` holds by construction.

    Args:
        frame: One well's rows, any order; sorted internally.
        split_date: First hold-out date. The first origin sits here.
        horizon: Rows to forecast at each origin.
        step: Rows between consecutive origins.
        min_train_rows: Folds with less training data than this are skipped.
    """
    ordered = frame.sort_values(date_column).reset_index(drop=True)
    dates = ordered[date_column]
    start = int(dates.searchsorted(split_date, side="left"))

    folds: list[Fold] = []
    for position in range(start, len(ordered) - horizon + 1, step):
        origin = dates.iloc[position]
        train = ordered[dates < origin]
        future = ordered[dates >= origin].head(horizon)
        if len(train) < min_train_rows or len(future) < horizon:
            continue
        folds.append(Fold(origin=origin, train=train, future=future))
    return folds


def blank_target(frame: pd.DataFrame) -> pd.DataFrame:
    """Copy with the target column set to NaN.

    Handed to every multi-step model so that reading the hold-out truth is not
    merely discouraged but impossible.
    """
    blanked = frame.copy()
    if TARGET in blanked.columns:
        blanked[TARGET] = np.nan
    return blanked


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


def evaluate_one_step(
    models: dict[str, Forecaster],
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> pd.DataFrame:
    """Fit each model on ``train`` and predict every hold-out day one step ahead."""
    results: list[pd.DataFrame] = []
    for name, model in models.items():
        if not model.supports(Regime.ONE_STEP):
            continue
        model.fit(train)
        predicted = model.predict_one_step(test)
        results.append(
            ForecastResult(
                model=name,
                regime=Regime.ONE_STEP,
                dates=test[DATE].reset_index(drop=True),
                y_true=test[TARGET].reset_index(drop=True),
                y_pred=pd.Series(np.asarray(predicted, dtype=float)),
            ).to_frame()
        )
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def evaluate_multi_step(
    factories: dict[str, Callable[[], Forecaster]],
    frame: pd.DataFrame,
    *,
    split_date: pd.Timestamp,
    horizon: int = 90,
    step: int = 30,
    on_error: str = "raise",
) -> pd.DataFrame:
    """Refit at each rolling origin and forecast ``horizon`` days with no feedback."""
    folds = rolling_origin_folds(frame, split_date=split_date, horizon=horizon, step=step)
    if not folds:
        return pd.DataFrame()

    results: list[pd.DataFrame] = []
    for name, factory in factories.items():
        probe = factory()
        if not probe.supports(Regime.MULTI_STEP):
            continue
        for fold in folds:
            model = factory()
            try:
                model.fit(fold.train)
                predicted = model.forecast(horizon, blank_target(fold.future))
            except Exception:  # noqa: BLE001 - one bad origin must not sink the run
                if on_error == "raise":
                    raise
                continue
            results.append(
                ForecastResult(
                    model=name,
                    regime=Regime.MULTI_STEP,
                    dates=fold.future[DATE].reset_index(drop=True),
                    y_true=fold.future[TARGET].reset_index(drop=True),
                    y_pred=pd.Series(np.asarray(predicted, dtype=float)[:horizon]),
                    horizon=pd.Series(np.arange(1, horizon + 1)),
                    origin=pd.Series([fold.origin] * horizon),
                ).to_frame()
            )
    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


# --------------------------------------------------------------------------
# Reporting
# --------------------------------------------------------------------------


def comparison_table(
    predictions: pd.DataFrame,
    *,
    baseline: str,
    producing_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """Summarise a predictions frame into one row per model.

    Args:
        predictions: Long frame from :func:`evaluate_one_step` or
            :func:`evaluate_multi_step`.
        baseline: Model name to measure skill against.
        producing_mask: Optional per-row mask marking on-stream days, used for
            the producing-days-only columns. Roughly 7% of days are shut in and
            predicting a zero from ``uptime = 0`` flatters R² without
            demonstrating any modelling.
    """
    if predictions.empty:
        return pd.DataFrame()

    frame = predictions.copy()
    if producing_mask is not None:
        frame["is_producing"] = producing_mask.to_numpy()

    baseline_rows = frame[frame["model"] == baseline]
    baseline_pred = baseline_rows["y_pred"].to_numpy() if not baseline_rows.empty else None

    rows = []
    for name, group in frame.groupby("model", sort=False):
        record: dict[str, object] = {"model": name, "n": len(group)}
        record.update(metric_row(group["y_true"], group["y_pred"]))
        if baseline_pred is not None and len(baseline_pred) == len(group):
            record["skill_vs_" + baseline] = skill_score(
                group["y_true"], group["y_pred"], baseline_pred
            )
        else:
            record["skill_vs_" + baseline] = float("nan")
        if "is_producing" in group.columns:
            producing = group[group["is_producing"]]
            producing_metrics = metric_row(producing["y_true"], producing["y_pred"])
            record["MAE_prod"] = producing_metrics["MAE"]
            record["R2_prod"] = producing_metrics["R2"]
        rows.append(record)

    table = pd.DataFrame(rows)
    return table.sort_values("RMSE").reset_index(drop=True)


def horizon_curve(predictions: pd.DataFrame, *, bins: tuple[int, ...] = (1, 7, 30, 60, 90)):
    """RMSE by forecast horizon, showing where each model's skill decays."""
    if predictions.empty or "horizon" not in predictions.columns:
        return pd.DataFrame()
    rows = []
    for name, group in predictions.groupby("model", sort=False):
        record: dict[str, object] = {"model": name}
        for upper in bins:
            window = group[group["horizon"] <= upper]
            record[f"RMSE@{upper}d"] = rmse(window["y_true"], window["y_pred"])
        rows.append(record)
    return pd.DataFrame(rows)
