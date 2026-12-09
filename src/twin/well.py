"""The well digital twin: metadata, live state, indicators and health.

``update(tick)`` is the whole interface. One timestamped record goes in, the
live state is replaced, the history buffer advances, and every indicator is
recomputed from the new state.

The history buffer exists because two of the indicators need more than the
current record. Forecast deviation runs the saved XGBoost model, whose feature
vector includes 7-day lags and 30-day rolling statistics, so the twin has to
carry enough past records to rebuild them. That is also why the buffer defaults
to 60 periods rather than 31: a rolling window shifted by one needs the row
before the window as well, and a little slack means the first forecast arrives
promptly rather than a month late.

**On the anomaly feed.** The drilling log and the production record share no
well and no dates: F-9A was drilled over 19 days in 2009, the producers report
daily from 2008 to 2016. So a production well has no anomaly score unless one
is attached explicitly, and ``anomaly_score`` returns NaN rather than inventing
one. The health index redistributes that weight rather than penalising the
well for a feed that does not exist.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import Settings, load_settings
from src.twin.health import HealthReport, health_index
from src.twin.indicators import (
    forecast_deviation,
    gas_oil_ratio,
    on_stream_efficiency,
    productivity_index,
    uptime,
    water_cut,
)
from src.twin.state import WellMetadata, WellState

DEFAULT_HISTORY = 60
WELL_COLUMN = "NPD_WELL_BORE_NAME"
DATE_COLUMN = "DATEPRD"
TARGET_COLUMN = "BORE_OIL_VOL"


@dataclass
class SavedForecaster:
    """The fitted XGBoost model for one well, loaded from ``models/``."""

    model: Any
    features: list[str]

    @classmethod
    def load(
        cls, well_id: str, settings: Settings | None = None
    ) -> SavedForecaster | None:
        """Load a well's saved model, or None if it was never fitted."""
        from src.forecasting.registry import model_dir, read_manifest

        settings = settings or load_settings()
        directory = model_dir(well_id, settings)
        path = directory / "xgboost.ubj"
        if not path.is_file():
            return None
        try:
            from xgboost import XGBRegressor

            manifest = read_manifest(directory)
            model = XGBRegressor()
            model.load_model(str(path))
        except Exception:  # noqa: BLE001 - an absent or stale model is not fatal
            return None
        return cls(model=model, features=list(manifest.get("features", [])))

    def predict(self, history: pd.DataFrame) -> float:
        """Predict the target for the last row of ``history``."""
        from src.features.production import build_production_features

        if history.empty:
            return math.nan
        frame, features = build_production_features(history)
        usable = [name for name in self.features if name in frame.columns]
        if len(usable) != len(self.features):
            return math.nan
        row = frame.iloc[[-1]][self.features]
        if row.isna().all(axis=1).iloc[0]:
            return math.nan
        return float(self.model.predict(row)[0])


class Well:
    """Digital twin of a single wellbore."""

    def __init__(
        self,
        metadata: WellMetadata,
        *,
        history: int = DEFAULT_HISTORY,
        forecaster: SavedForecaster | None = None,
        anomaly_scores: pd.Series | None = None,
        anomaly_flags: pd.Series | None = None,
    ) -> None:
        self.metadata = metadata
        self.state = WellState()
        self._history: deque[dict[str, Any]] = deque(maxlen=history)
        self.forecaster = forecaster
        self.anomaly_scores = anomaly_scores
        self.anomaly_flags = anomaly_flags
        self._last_forecast: float = math.nan

    # -- ingestion ---------------------------------------------------------

    def update(self, tick: pd.Series | dict[str, Any]) -> WellState:
        """Ingest one timestamped record and refresh all derived state.

        Raises:
            ValueError: If the record carries no timestamp, or goes backwards
                in time. A twin that accepts out-of-order ticks silently
                corrupts every lag feature downstream of it.
        """
        record = dict(tick)
        state = WellState.from_record(record)
        if state.timestamp is None:
            raise ValueError("tick must carry a timestamp (DATEPRD or 'timestamp')")
        if self.state.timestamp is not None and state.timestamp < self.state.timestamp:
            raise ValueError(
                f"tick at {state.timestamp} precedes current state at "
                f"{self.state.timestamp}; replay must be chronological"
            )

        self.state = state
        self._history.append(record)
        self._last_forecast = math.nan  # invalidated by the new record
        return state

    def replay(self, ticks: Iterable[pd.Series | dict[str, Any]]) -> WellState:
        """Feed a sequence of records in order."""
        for tick in ticks:
            self.update(tick)
        return self.state

    def history_frame(self) -> pd.DataFrame:
        """The buffered records as a frame, oldest first."""
        if not self._history:
            return pd.DataFrame()
        frame = pd.DataFrame(list(self._history))
        if DATE_COLUMN in frame.columns:
            frame[DATE_COLUMN] = pd.to_datetime(frame[DATE_COLUMN], errors="coerce")
        if WELL_COLUMN not in frame.columns:
            frame[WELL_COLUMN] = self.metadata.well_id
        return frame

    # -- indicators --------------------------------------------------------

    def water_cut(self) -> float:
        return water_cut(self.state.oil, self.state.water)

    def gor(self) -> float:
        return gas_oil_ratio(self.state.gas, self.state.oil)

    def uptime(self) -> float:
        return uptime(self.state.on_stream_hrs)

    def on_stream_efficiency(self, periods: int | None = None) -> float:
        """Uptime across the buffered history, or its last ``periods``."""
        hours = [record.get("ON_STREAM_HRS") for record in self._history]
        if periods is not None:
            hours = hours[-periods:]
        return on_stream_efficiency(hours)

    def productivity_index(self) -> float:
        return productivity_index(
            self.state.oil, self.state.downhole_pressure, self.state.wellhead_pressure
        )

    def predicted_oil(self) -> float:
        """The saved model's prediction for the current period."""
        if self.forecaster is None:
            return math.nan
        if not math.isnan(self._last_forecast):
            return self._last_forecast
        self._last_forecast = self.forecaster.predict(self.history_frame())
        return self._last_forecast

    def forecast_deviation(self) -> float:
        """Signed shortfall of actual oil against the model's prediction."""
        return forecast_deviation(self.state.oil, self.predicted_oil())

    def anomaly_score(self) -> float:
        """Latest anomaly score at or before the current timestamp."""
        return self._anomaly_lookup(self.anomaly_scores, default=math.nan)

    def anomaly_flagged(self) -> bool:
        value = self._anomaly_lookup(self.anomaly_flags, default=0.0)
        return bool(value) and not math.isnan(value)

    def _anomaly_lookup(self, series: pd.Series | None, *, default: float) -> float:
        if series is None or series.empty or self.state.timestamp is None:
            return default
        timestamp = self.state.timestamp
        index = series.index
        if getattr(index, "tz", None) is not None and timestamp.tzinfo is None:
            timestamp = timestamp.tz_localize(index.tz)
        elif getattr(index, "tz", None) is None and timestamp.tzinfo is not None:
            timestamp = timestamp.tz_localize(None)
        earlier = series.loc[:timestamp]
        if earlier.empty:
            return default
        value = earlier.iloc[-1]
        return float(value) if pd.notna(value) else default

    def indicators(self) -> dict[str, float]:
        """Every condition indicator, by the name the health index expects."""
        return {
            "water_cut": self.water_cut(),
            "gor": self.gor(),
            "uptime": self.uptime(),
            "on_stream_efficiency": self.on_stream_efficiency(),
            "forecast_deviation": self.forecast_deviation(),
            "predicted_oil": self.predicted_oil(),
            "anomaly": self.anomaly_score(),
            "productivity_index": self.productivity_index(),
        }

    def health(self) -> HealthReport:
        """Composite 0-100 health index and green/amber/red status."""
        return health_index(
            self.indicators(), anomaly_flagged=self.anomaly_flagged()
        )

    def snapshot(self) -> dict[str, Any]:
        """Everything a dashboard needs for one well, in one dict."""
        report = self.health()
        return {
            "well_id": self.metadata.well_id,
            "timestamp": self.state.timestamp,
            "field": self.metadata.field_name,
            "facility": self.metadata.facility_name,
            "roles": self.metadata.well_types,
            **self.state.as_dict(),
            **self.indicators(),
            "health_index": report.index,
            "status": report.status,
            "reasons": "; ".join(report.reasons),
        }

    def __repr__(self) -> str:
        stamp = self.state.timestamp.date() if self.state.timestamp else "no data"
        return f"<Well {self.metadata.well_id} @ {stamp}>"


def load_anomaly_scores(
    well_id: str, settings: Settings | None = None
) -> tuple[pd.Series | None, pd.Series | None]:
    """Read a well's persisted anomaly scores, if src.anomaly has been run.

    Returns ``(scores, flags)``, both None when no run exists for the well.
    """
    from src.forecasting.registry import model_dir

    settings = settings or load_settings()
    directory = Path(model_dir(well_id, settings)) / "anomaly"
    for name, reader in (("scores.parquet", pd.read_parquet), ("scores.csv", pd.read_csv)):
        path = directory / name
        if not path.is_file():
            continue
        try:
            frame = reader(path)
        except Exception:  # noqa: BLE001 - a corrupt cache is not fatal
            continue
        if not isinstance(frame.index, pd.DatetimeIndex):
            stamp = next(
                (c for c in ("time_s", "timestamp", "index") if c in frame.columns), None
            )
            if stamp is None:
                continue
            frame = frame.set_index(pd.to_datetime(frame[stamp], errors="coerce"))
        scores = frame.get("combined_score")
        flags = frame.get("combined_flag")
        return scores, flags
    return None, None
