"""The contract every forecaster implements.

Two regimes, because the five models do not naturally answer the same question:

``ONE_STEP``
    Predict day *t* knowing the truth up to *t-1*. This is what a model with
    lag-1 features does, and it is what operations actually run. The honest
    baseline is persistence, which on 15/9-F-12 already scores R² 0.880, so
    raw R² in this regime says little, and skill against persistence says
    everything.

``MULTI_STEP``
    Fit at an origin and forecast *h* days with no further sight of the truth.
    This is what a decline curve does, and it is the question a reserves
    estimate asks. XGBoost and the LSTM can be run here too, recursively
    feeding their own output back into the lag features.

A model may support one regime or both; :meth:`Forecaster.supports` says which,
and the evaluator skips what a model cannot do rather than faking it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np
import pandas as pd

TARGET = "BORE_OIL_VOL"
DATE = "DATEPRD"
WELL = "NPD_WELL_BORE_NAME"


class Regime(StrEnum):
    """Which forecasting question a model is answering."""

    ONE_STEP = "one_step"
    MULTI_STEP = "multi_step"


class NotFittedError(RuntimeError):
    """Raised when predict is called before fit."""


class UnsupportedRegime(RuntimeError):
    """Raised when a model is asked for a regime it does not implement."""


@dataclass
class ForecastResult:
    """Predictions aligned to dates, with the regime that produced them."""

    model: str
    regime: Regime
    dates: pd.Series
    y_true: pd.Series
    y_pred: pd.Series
    horizon: pd.Series | None = None
    origin: pd.Series | None = None
    meta: dict[str, object] = field(default_factory=dict)

    def to_frame(self) -> pd.DataFrame:
        data = {
            "model": self.model,
            "regime": self.regime.value,
            DATE: self.dates.to_numpy(),
            "y_true": self.y_true.to_numpy(),
            "y_pred": self.y_pred.to_numpy(),
        }
        if self.horizon is not None:
            data["horizon"] = self.horizon.to_numpy()
        if self.origin is not None:
            data["origin"] = self.origin.to_numpy()
        return pd.DataFrame(data)


class Forecaster(ABC):
    """Base class for every model in this package.

    Implementations must not read the target beyond what the regime allows.
    ``fit`` sees training rows only; ``forecast`` receives a frame of future
    rows whose target column may be entirely NaN and must never depend on it.
    """

    name: str = "forecaster"
    regimes: tuple[Regime, ...] = (Regime.ONE_STEP,)

    def __init__(self) -> None:
        self._fitted = False

    def supports(self, regime: Regime) -> bool:
        return regime in self.regimes

    def _require_fitted(self) -> None:
        if not self._fitted:
            raise NotFittedError(f"{self.name} has not been fitted")

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> Forecaster:
        """Fit on training rows. Must not see hold-out rows."""

    def predict_one_step(self, future: pd.DataFrame) -> np.ndarray:
        """Predict each row of ``future`` given truth up to the row before.

        ``future`` carries the realised lag features, so this is a genuine
        one-step-ahead prediction rather than a forecast.
        """
        raise UnsupportedRegime(f"{self.name} does not implement one-step prediction")

    def forecast(self, horizon: int, future: pd.DataFrame | None = None) -> np.ndarray:
        """Forecast ``horizon`` steps beyond the fitted data.

        Args:
            horizon: Number of steps ahead.
            future: Optional exogenous rows. The target column, if present,
                must be ignored: the evaluator blanks it to prove as much.
        """
        raise UnsupportedRegime(f"{self.name} does not implement multi-step forecasting")

    def save(self, directory) -> None:  # noqa: B027 - optional hook, not abstract
        """Persist the fitted model. Default is a no-op for stateless models."""
        return None

    def __repr__(self) -> str:
        state = "fitted" if self._fitted else "unfitted"
        return f"<{type(self).__name__} {self.name} ({state})>"
