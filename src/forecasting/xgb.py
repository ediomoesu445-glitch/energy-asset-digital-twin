"""XGBoost on the engineered lag/rolling features.

One-step is straightforward: the hold-out rows already carry realised lag
features, so the model predicts each day from yesterday's truth.

Multi-step is where the honesty lives. Running a lag-based model forward means
regenerating its own inputs from its own output, and two assumptions have to be
made explicit:

1. **Target history becomes self-referential.** After the first step, the lag
   and rolling features are computed from predictions, not observations. Error
   compounds; that is a real property of the method, not a bug to hide.
2. **Drivers are held at their last observed value.** Tomorrow's downhole
   pressure is no more known than tomorrow's oil, so reading it out of the
   hold-out frame would be leakage dressed as an exogenous input. Freezing the
   operating conditions at the forecast origin is the assumption an engineer
   would actually make.

Neither assumption lets the model see a hold-out target, which
``tests/test_forecasting.py`` verifies by blanking the target to NaN.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.base import DATE, TARGET, Forecaster, Regime

_LAG_RE = re.compile(rf"^{re.escape(TARGET)}_lag(\d+)$")
_ROLL_RE = re.compile(rf"^{re.escape(TARGET)}_roll(\d+)_(mean|std)$")


class RecursiveFeatureBuilder:
    """Rebuilds a feature row from a running target history.

    ``history`` holds observed-then-predicted target values, oldest first, and
    always ends at *t-1* for the row being predicted at *t*. Rolling features
    were built with ``shift=1``, so a window of ``w`` covers exactly the last
    ``w`` entries of the history.
    """

    def __init__(self, features: list[str], frozen_drivers: pd.Series) -> None:
        self.features = features
        self.frozen = frozen_drivers
        self.max_lookback = 1
        for name in features:
            lag = _LAG_RE.match(name)
            roll = _ROLL_RE.match(name)
            if lag:
                self.max_lookback = max(self.max_lookback, int(lag.group(1)))
            elif roll:
                self.max_lookback = max(self.max_lookback, int(roll.group(1)))

    def row(self, history: list[float]) -> np.ndarray:
        values = np.empty(len(self.features), dtype=float)
        series = np.asarray(history, dtype=float)
        for index, name in enumerate(self.features):
            lag = _LAG_RE.match(name)
            roll = _ROLL_RE.match(name)
            if lag:
                offset = int(lag.group(1))
                values[index] = series[-offset] if len(series) >= offset else np.nan
            elif roll:
                window = int(roll.group(1))
                stat = roll.group(2)
                if len(series) < window:
                    values[index] = np.nan
                else:
                    chunk = series[-window:]
                    values[index] = chunk.mean() if stat == "mean" else chunk.std(ddof=1)
            else:
                values[index] = float(self.frozen.get(name, np.nan))
        return values


class XGBForecaster(Forecaster):
    """Gradient-boosted trees over the production feature matrix."""

    name = "xgboost"
    regimes = (Regime.ONE_STEP, Regime.MULTI_STEP)

    def __init__(
        self,
        features: list[str],
        *,
        n_estimators: int = 400,
        max_depth: int = 5,
        learning_rate: float = 0.05,
        subsample: float = 0.9,
        colsample_bytree: float = 0.9,
        random_state: int = 0,
    ) -> None:
        super().__init__()
        self.features = list(features)
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "random_state": random_state,
            "objective": "reg:squarederror",
        }
        self.model_ = None
        self._history: list[float] = []
        self._frozen_drivers: pd.Series | None = None

    def fit(self, train: pd.DataFrame) -> XGBForecaster:
        from xgboost import XGBRegressor

        from src.features.production import assert_no_leakage

        assert_no_leakage(self.features)

        ordered = train.sort_values(DATE)
        target = pd.to_numeric(ordered[TARGET], errors="coerce")
        usable = target.notna()
        self.model_ = XGBRegressor(**self.params)
        self.model_.fit(ordered.loc[usable, self.features], target[usable])

        builder_span = RecursiveFeatureBuilder(self.features, pd.Series(dtype=float))
        self._history = (
            target.ffill().fillna(0.0).to_numpy()[-builder_span.max_lookback :].tolist()
        )
        driver_names = [
            name
            for name in self.features
            if not _LAG_RE.match(name) and not _ROLL_RE.match(name)
        ]
        self._frozen_drivers = ordered.iloc[-1][driver_names]
        self._fitted = True
        return self

    def predict_one_step(self, future: pd.DataFrame) -> np.ndarray:
        self._require_fitted()
        predicted = self.model_.predict(future[self.features])
        return np.clip(np.asarray(predicted, dtype=float), 0.0, None)

    def forecast(self, horizon: int, future: pd.DataFrame | None = None) -> np.ndarray:
        """Recursive multi-step. Never reads ``future``'s target column."""
        self._require_fitted()
        assert self._frozen_drivers is not None
        builder = RecursiveFeatureBuilder(self.features, self._frozen_drivers)

        history = list(self._history)
        predictions = np.empty(horizon, dtype=float)
        for step in range(horizon):
            row = builder.row(history).reshape(1, -1)
            value = float(
                self.model_.predict(pd.DataFrame(row, columns=self.features))[0]
            )
            value = max(value, 0.0)
            predictions[step] = value
            history.append(value)
        return predictions

    def save(self, directory) -> None:
        self._require_fitted()
        path = Path(directory) / f"{self.name}.ubj"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model_.save_model(str(path))
