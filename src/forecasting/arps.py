"""Arps decline-curve analysis.

The one model here that can extrapolate. Trees and neural nets interpolate
within their training range; 15/9-F-12's hold-out mean is 78% below its
training mean, so a purely data-driven model has no mechanism to reach it.
Arps does, because the decline is written into the functional form.

    exponential  (b = 0)      q(t) = qi * exp(-Di * t)
    hyperbolic   (0 < b < 1)  q(t) = qi / (1 + b * Di * t) ** (1 / b)
    harmonic     (b = 1)      q(t) = qi / (1 + Di * t)

Three fitting decisions that matter more than the optimiser:

* **Fit the rate, not the volume.** ``BORE_OIL_VOL`` is a daily volume, so a
  half-day of downtime looks identical to a halving of deliverability. Volumes
  are divided by uptime first, and only days above ``min_uptime`` are used.
* **Fit from the peak.** Early life is buildup, not decline. Starting the fit
  at the maximum rate keeps ramp-up out of the decline constant.
* **Exclude shut-in days.** A zero-rate day is an operational fact, not a point
  on the reservoir's decline curve.

Predictions are therefore full-uptime rates. On a shut-in hold-out day the
model will over-predict, which is real forecast error and is left visible,
that is what the producing-days-only metric in ``evaluate`` is for.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.forecasting.base import DATE, TARGET, Forecaster, Regime

ArpsKind = Literal["exponential", "hyperbolic", "harmonic", "auto"]

#: Below this, the hyperbolic form is numerically the exponential one.
_B_EPS = 1e-6

ON_STREAM = "ON_STREAM_HRS"
FULL_DAY_HOURS = 24.0


@dataclass
class ArpsParams:
    """A fitted Arps curve."""

    qi: float
    di: float
    b: float
    kind: str
    t0: str
    train_rmse: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


def arps_rate(t: np.ndarray, qi: float, di: float, b: float) -> np.ndarray:
    """Arps rate at elapsed time ``t`` (days).

    Handles b -> 0 as the exponential limit rather than dividing by zero.
    """
    t = np.asarray(t, dtype=float)
    if abs(b) < _B_EPS:
        return qi * np.exp(-di * t)
    base = 1.0 + b * di * t
    # Guard the branch where a hyperbolic fit is extrapolated past its pole.
    base = np.where(base <= 0, np.nan, base)
    return qi / base ** (1.0 / b)


def _residuals(params: np.ndarray, t: np.ndarray, q: np.ndarray, b_fixed: float | None):
    if b_fixed is None:
        qi, di, b = params
    else:
        qi, di = params
        b = b_fixed
    predicted = arps_rate(t, qi, di, b)
    return np.nan_to_num(predicted - q, nan=1e6, posinf=1e6, neginf=-1e6)


def fit_arps(
    t: np.ndarray,
    q: np.ndarray,
    *,
    kind: ArpsKind = "hyperbolic",
    b_max: float = 2.0,
) -> tuple[float, float, float, float]:
    """Least-squares fit of an Arps curve.

    Args:
        t: Elapsed days from the decline origin.
        q: Rate at each ``t``. Must be positive.
        kind: Which family to fit. ``"auto"`` fits all three and keeps the
            lowest RMSE.
        b_max: Upper bound on ``b``. Values above 1 do occur in transient flow,
            so the default is deliberately looser than the textbook 0-1.

    Returns:
        ``(qi, di, b, rmse)``.
    """
    t = np.asarray(t, dtype=float)
    q = np.asarray(q, dtype=float)
    if t.size < 3:
        raise ValueError(f"Need at least 3 points to fit a decline curve, got {t.size}")

    if kind == "auto":
        best: tuple[float, float, float, float] | None = None
        for candidate in ("exponential", "hyperbolic", "harmonic"):
            result = fit_arps(t, q, kind=candidate, b_max=b_max)
            if best is None or result[3] < best[3]:
                best = result
        assert best is not None
        return best

    qi_guess = float(np.nanmax(q))
    # A decline of ~0.1%/day is a reasonable neutral start for a mature well.
    di_guess = 1e-3

    if kind == "exponential":
        b_fixed, x0 = 0.0, np.array([qi_guess, di_guess])
        bounds = ([1e-9, 1e-9], [np.inf, 1.0])
    elif kind == "harmonic":
        b_fixed, x0 = 1.0, np.array([qi_guess, di_guess])
        bounds = ([1e-9, 1e-9], [np.inf, 1.0])
    else:
        b_fixed, x0 = None, np.array([qi_guess, di_guess, 0.5])
        bounds = ([1e-9, 1e-9, 0.0], [np.inf, 1.0, b_max])

    solution = least_squares(
        _residuals, x0=x0, bounds=bounds, args=(t, q, b_fixed), max_nfev=10_000
    )
    if b_fixed is None:
        qi, di, b = solution.x
    else:
        qi, di = solution.x
        b = b_fixed

    rmse = float(np.sqrt(np.mean((arps_rate(t, qi, di, b) - q) ** 2)))
    return float(qi), float(di), float(b), rmse


class ArpsForecaster(Forecaster):
    """Decline-curve forecaster over a well's daily production."""

    regimes = (Regime.ONE_STEP, Regime.MULTI_STEP)

    def __init__(
        self,
        kind: ArpsKind = "auto",
        *,
        min_uptime: float = 0.5,
        from_peak: bool = True,
    ) -> None:
        super().__init__()
        self.kind = kind
        self.min_uptime = min_uptime
        self.from_peak = from_peak
        self.name = f"arps_{kind}"
        self.params: ArpsParams | None = None
        self._origin: pd.Timestamp | None = None

    def _rates(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Uptime-normalised producing-day rates."""
        working = frame[[DATE, TARGET]].copy()
        if ON_STREAM in frame.columns:
            uptime = (
                pd.to_numeric(frame[ON_STREAM], errors="coerce") / FULL_DAY_HOURS
            ).clip(0.0, 1.0)
        else:
            uptime = pd.Series(1.0, index=frame.index)
        working["uptime"] = uptime.to_numpy()
        working["rate"] = pd.to_numeric(working[TARGET], errors="coerce") / working[
            "uptime"
        ].where(working["uptime"] > 0)
        return working[(working["uptime"] >= self.min_uptime) & (working["rate"] > 0)]

    def fit(self, train: pd.DataFrame) -> ArpsForecaster:
        ordered = train.sort_values(DATE)
        rates = self._rates(ordered).dropna(subset=["rate"])
        if rates.empty:
            raise ValueError("No producing days available to fit a decline curve")

        if self.from_peak:
            peak_position = rates["rate"].to_numpy().argmax()
            rates = rates.iloc[peak_position:]
        if len(rates) < 3:
            raise ValueError(
                f"Only {len(rates)} producing days after the peak; cannot fit Arps"
            )

        self._origin = rates[DATE].iloc[0]
        elapsed = (rates[DATE] - self._origin).dt.total_seconds().to_numpy() / 86400.0
        qi, di, b, rmse = fit_arps(elapsed, rates["rate"].to_numpy(), kind=self.kind)

        resolved = self.kind
        if self.kind == "auto":
            resolved = (
                "exponential"
                if abs(b) < _B_EPS
                else "harmonic"
                if abs(b - 1.0) < _B_EPS
                else "hyperbolic"
            )
        self.params = ArpsParams(
            qi=qi, di=di, b=b, kind=resolved, t0=str(self._origin.date()), train_rmse=rmse
        )
        self._fitted = True
        return self

    def _predict_dates(self, dates: pd.Series) -> np.ndarray:
        self._require_fitted()
        assert self.params is not None and self._origin is not None
        elapsed = (
            pd.to_datetime(dates) - self._origin
        ).dt.total_seconds().to_numpy() / 86400.0
        predicted = arps_rate(elapsed, self.params.qi, self.params.di, self.params.b)
        return np.clip(np.nan_to_num(predicted, nan=0.0), 0.0, None)

    def predict_one_step(self, future: pd.DataFrame) -> np.ndarray:
        """Arps ignores recent truth, so one-step is the same curve evaluation."""
        return self._predict_dates(future[DATE])

    def forecast(self, horizon: int, future: pd.DataFrame | None = None) -> np.ndarray:
        if future is None:
            raise ValueError("ArpsForecaster.forecast needs future rows carrying dates")
        return self._predict_dates(future[DATE].iloc[:horizon])

    def save(self, directory) -> None:
        self._require_fitted()
        assert self.params is not None
        path = Path(directory) / f"{self.name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.params.to_json(), encoding="utf-8")
