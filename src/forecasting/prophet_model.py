"""Prophet wrapper.

Module named ``prophet_model`` so it cannot shadow the installed ``prophet``
package on the import path.

Like Arps, Prophet fits a curve over calendar time and does not consume recent
actuals. Its "one-step" prediction is therefore the same curve evaluated at the
hold-out dates, not a genuine one-step-ahead update. That is reported honestly
rather than papered over: in the one-step table Prophet and Arps are competing
with one hand tied, and the comparison to make there is between the models that
actually use lag-1 truth.

Seasonality is configured for the physics rather than the defaults. Daily
seasonality is meaningless on daily-aggregated volumes, and weekly seasonality
would fit maintenance scheduling rather than reservoir behaviour, so both are
off. Yearly is left on: offshore intervention campaigns do cluster seasonally.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.base import DATE, TARGET, Forecaster, Regime

# Prophet and cmdstanpy are extremely chatty at INFO level.
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

#: Prophet's own threshold for identifying a yearly cycle: roughly two years.
YEARLY_MIN_DAYS = 730


class ProphetForecaster(Forecaster):
    """Prophet on the daily oil series."""

    name = "prophet"
    regimes = (Regime.ONE_STEP, Regime.MULTI_STEP)

    def __init__(
        self,
        *,
        yearly_seasonality: bool | str = "auto",
        yearly_min_days: int = YEARLY_MIN_DAYS,
        weekly_seasonality: bool = False,
        daily_seasonality: bool = False,
        growth: str = "linear",
        log_scale: bool = True,
    ) -> None:
        super().__init__()
        self.yearly_seasonality = yearly_seasonality
        self.yearly_min_days = yearly_min_days
        self.weekly_seasonality = weekly_seasonality
        self.daily_seasonality = daily_seasonality
        self.growth = growth
        self.log_scale = log_scale
        self.model_ = None
        self._last_date: pd.Timestamp | None = None
        #: Whether a yearly term was actually fitted, decided per fit.
        self.yearly_used_: bool | None = None
        self.train_span_days_: int | None = None

    def fit(self, train: pd.DataFrame) -> ProphetForecaster:
        from prophet import Prophet

        ordered = train.sort_values(DATE)
        values = pd.to_numeric(ordered[TARGET], errors="coerce")
        frame = pd.DataFrame(
            {
                "ds": pd.to_datetime(ordered[DATE]).dt.tz_localize(None),
                "y": np.log1p(values.clip(lower=0.0)) if self.log_scale else values,
            }
        ).dropna(subset=["y"])

        span = frame["ds"].max() - frame["ds"].min()
        self.train_span_days_ = int(span.days)
        self.yearly_used_ = self._decide_yearly(self.train_span_days_)

        self.model_ = Prophet(
            yearly_seasonality=self.yearly_used_,
            weekly_seasonality=self.weekly_seasonality,
            daily_seasonality=self.daily_seasonality,
            growth=self.growth,
        )
        self.model_.fit(frame)
        self._last_date = frame["ds"].max()
        self._fitted = True
        return self

    def _decide_yearly(self, span_days: int) -> bool:
        """Fit a yearly term only with enough history to identify one.

        Prophet's own guidance is roughly two years; below that the
        trend/seasonality decomposition is under-identified and the split
        between them becomes unstable and version-dependent. 15/9-F-1 C has
        596 days of training history, so it was fitting a yearly cycle it
        could not resolve - Prophet warned about it on every fold, and its
        one-step R2 there was -0.65.

        The choice is made from the span actually seen, not the well, so a
        rolling-origin fold that has grown past the threshold gets the yearly
        term and an earlier one does not.
        """
        if self.yearly_seasonality != "auto":
            return bool(self.yearly_seasonality)
        return span_days >= self.yearly_min_days

    def _predict_dates(self, dates: pd.Series) -> np.ndarray:
        self._require_fitted()
        future = pd.DataFrame({"ds": pd.to_datetime(dates).dt.tz_localize(None)})
        predicted = self.model_.predict(future)["yhat"].to_numpy()
        if self.log_scale:
            predicted = np.expm1(predicted)
        return np.clip(np.nan_to_num(predicted, nan=0.0), 0.0, None)

    def predict_one_step(self, future: pd.DataFrame) -> np.ndarray:
        """Curve evaluation; Prophet does not consume recent actuals."""
        return self._predict_dates(future[DATE])

    def forecast(self, horizon: int, future: pd.DataFrame | None = None) -> np.ndarray:
        self._require_fitted()
        if future is not None:
            return self._predict_dates(future[DATE].iloc[:horizon])
        assert self._last_date is not None
        dates = pd.date_range(
            self._last_date + pd.Timedelta(days=1), periods=horizon, freq="D"
        )
        return self._predict_dates(pd.Series(dates))

    def save(self, directory) -> None:
        self._require_fitted()
        from prophet.serialize import model_to_json

        path = Path(directory) / f"{self.name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(model_to_json(self.model_), encoding="utf-8")
