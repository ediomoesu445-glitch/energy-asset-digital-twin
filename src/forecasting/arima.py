"""ARIMA / SARIMAX via statsmodels.

Two implementation notes worth knowing before reading the numbers.

**One-step here is genuinely one-step.** ``results.append(actuals, refit=False)``
extends the state-space filter with the observed hold-out values without
re-estimating any parameters, and the resulting ``fittedvalues`` are true
one-step-ahead predictions. The parameters never see the hold-out; only the
filter state does, which is exactly the information an operational one-step
forecast has.

**Order selection happens once.** A grid search at each of eighteen rolling
origins would dominate the runtime and, worse, would let the hold-out influence
model structure. :func:`select_order` is called once on the initial training
split and the chosen order is reused at every origin, refitting parameters
only.

The series is modelled on a ``log1p`` scale: daily oil is non-negative, spans
three orders of magnitude, and declines multiplicatively. Forecasts are mapped
back with ``expm1`` and clipped at zero.
"""

from __future__ import annotations

import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecasting.base import DATE, TARGET, Forecaster, Regime

DEFAULT_ORDER = (1, 1, 1)


def _to_model_scale(values: np.ndarray, log_scale: bool) -> np.ndarray:
    return np.log1p(np.clip(values, 0.0, None)) if log_scale else values


def _from_model_scale(values: np.ndarray, log_scale: bool) -> np.ndarray:
    restored = np.expm1(values) if log_scale else values
    return np.clip(np.nan_to_num(restored, nan=0.0), 0.0, None)


def select_order(
    series: pd.Series,
    *,
    p_values: tuple[int, ...] = (0, 1, 2),
    d_values: tuple[int, ...] = (0, 1),
    q_values: tuple[int, ...] = (0, 1, 2),
    log_scale: bool = True,
) -> tuple[int, int, int]:
    """Pick ``(p, d, q)`` by AIC on the training series only.

    Fits that fail to converge are skipped rather than crashing the search.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    endog = _to_model_scale(
        pd.to_numeric(series, errors="coerce").ffill().fillna(0.0).to_numpy(), log_scale
    )
    best_order, best_aic = DEFAULT_ORDER, np.inf

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in product(p_values, d_values, q_values):
            if order == (0, 0, 0):
                continue
            try:
                fitted = SARIMAX(
                    endog,
                    order=order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False)
            except Exception:  # noqa: BLE001 - a failed candidate is just skipped
                continue
            if np.isfinite(fitted.aic) and fitted.aic < best_aic:
                best_order, best_aic = order, float(fitted.aic)
    return best_order


class ArimaForecaster(Forecaster):
    """SARIMAX on the daily oil series."""

    regimes = (Regime.ONE_STEP, Regime.MULTI_STEP)

    def __init__(
        self,
        order: tuple[int, int, int] = DEFAULT_ORDER,
        *,
        log_scale: bool = True,
    ) -> None:
        super().__init__()
        self.order = order
        self.log_scale = log_scale
        self.name = f"arima{order}".replace(" ", "")
        self.result_ = None

    def fit(self, train: pd.DataFrame) -> ArimaForecaster:
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        ordered = train.sort_values(DATE)
        values = pd.to_numeric(ordered[TARGET], errors="coerce").ffill().fillna(0.0)
        endog = _to_model_scale(values.to_numpy(), self.log_scale)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.result_ = SARIMAX(
                endog,
                order=self.order,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False)
        self._fitted = True
        return self

    def predict_one_step(self, future: pd.DataFrame) -> np.ndarray:
        """Extend the filter with observed values, without refitting parameters."""
        self._require_fitted()
        actuals = pd.to_numeric(future[TARGET], errors="coerce").ffill().fillna(0.0)
        endog = _to_model_scale(actuals.to_numpy(), self.log_scale)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            extended = self.result_.append(endog, refit=False)
        predicted = np.asarray(extended.fittedvalues)[-len(endog) :]
        return _from_model_scale(predicted, self.log_scale)

    def forecast(self, horizon: int, future: pd.DataFrame | None = None) -> np.ndarray:
        self._require_fitted()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            predicted = np.asarray(self.result_.forecast(steps=horizon))
        return _from_model_scale(predicted, self.log_scale)

    def save(self, directory) -> None:
        self._require_fitted()
        path = Path(directory) / f"{self.name}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.result_.save(str(path))
