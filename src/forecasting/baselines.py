"""The naive models every other model has to beat.

These exist because raw R² is a poor judge on a highly autocorrelated daily
series. On 15/9-F-12, predicting "the same as yesterday" scores R² 0.880 in the
one-step regime, comfortably past a 0.8 quality gate while containing no model
at all. Reporting skill against these baselines is what separates a model that
learned the reservoir from one that learned the autocorrelation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecasting.base import DATE, TARGET, Forecaster, Regime


class PersistenceForecaster(Forecaster):
    """One-step: tomorrow equals today.

    Uses the realised lag-1 column when present, which is what a one-step model
    is entitled to, and falls back to shifting the target within the frame.
    """

    name = "persistence"
    regimes = (Regime.ONE_STEP,)

    def __init__(self, lag_column: str = f"{TARGET}_lag1") -> None:
        super().__init__()
        self.lag_column = lag_column
        self._last_train_value = np.nan

    def fit(self, train: pd.DataFrame) -> PersistenceForecaster:
        ordered = train.sort_values(DATE)
        values = pd.to_numeric(ordered[TARGET], errors="coerce").dropna()
        self._last_train_value = float(values.iloc[-1]) if len(values) else 0.0
        self._fitted = True
        return self

    def predict_one_step(self, future: pd.DataFrame) -> np.ndarray:
        self._require_fitted()
        if self.lag_column in future.columns:
            predicted = pd.to_numeric(future[self.lag_column], errors="coerce")
        else:
            predicted = pd.to_numeric(future[TARGET], errors="coerce").shift(1)
        return predicted.fillna(self._last_train_value).to_numpy(dtype=float)


class LastValueForecaster(Forecaster):
    """Multi-step: hold the last observed training value flat.

    The standard random-walk benchmark for a forecast. It is deliberately
    unflattering to itself over long horizons (on a declining well a flat line
    drifts badly), which is exactly the point of comparing against it.
    """

    name = "last_value"
    regimes = (Regime.MULTI_STEP,)

    def __init__(self, window: int = 1) -> None:
        super().__init__()
        self.window = window
        self._level = np.nan

    def fit(self, train: pd.DataFrame) -> LastValueForecaster:
        ordered = train.sort_values(DATE)
        values = pd.to_numeric(ordered[TARGET], errors="coerce").dropna()
        if values.empty:
            self._level = 0.0
        else:
            self._level = float(values.iloc[-self.window :].mean())
        self._fitted = True
        return self

    def forecast(self, horizon: int, future: pd.DataFrame | None = None) -> np.ndarray:
        self._require_fitted()
        return np.full(horizon, self._level, dtype=float)
