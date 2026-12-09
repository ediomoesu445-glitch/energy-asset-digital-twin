"""Isolation Forest baseline.

Deliberately the plainest detector in the set: no time structure, no sequence
model, one score per bin from the channel values alone. If a more elaborate
model cannot beat this on the same data, the elaboration is not earning its
place.

Rows where a channel is missing are scored ``NaN`` rather than imputed.
Imputing here would invent the values the detector then judges, and the whole
point of the two-tier design is that some stretches genuinely lack standpipe
pressure and surface torque. An honest gap beats a fabricated reading.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.features.scaling import fit_scaler


@dataclass
class IsolationForestDetector:
    """Per-bin anomaly score from an Isolation Forest.

    Scores are oriented so that **higher means more anomalous**, the opposite
    of scikit-learn's convention, so every detector in this package reads the
    same way.
    """

    columns: list[str]
    n_estimators: int = 200
    contamination: float = 0.01
    max_samples: int | str = "auto"
    random_state: int = 0

    def __post_init__(self) -> None:
        self.model_: IsolationForest | None = None
        self.scaler_ = None
        self.threshold_: float = np.nan
        self.train_scores_: np.ndarray | None = None
        self.calibrated_on: int = 0

    def fit(self, train: pd.DataFrame) -> IsolationForestDetector:
        """Fit the scaler and forest on training rows only."""
        usable = train[self.columns].dropna()
        if usable.empty:
            raise ValueError("No complete rows available to fit the Isolation Forest")

        self.scaler_ = fit_scaler(usable, self.columns, kind="robust")
        scaled = self.scaler_.transform(usable)[self.columns]

        self.model_ = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            max_samples=self.max_samples,
            random_state=self.random_state,
        ).fit(scaled)

        self.train_scores_ = -self.model_.score_samples(scaled)
        # The bar is set by the training distribution, never by the data being
        # scored, so adding more data cannot move the threshold under itself.
        self.threshold_ = float(
            np.quantile(self.train_scores_, 1.0 - self.contamination)
        )
        return self

    def calibrate(self, frame: pd.DataFrame, *, target_rate: float | None = None) -> float:
        """Reset the threshold from data the forest was **not** fitted on.

        The provisional threshold from :meth:`fit` reproduces
        ``contamination`` on the fitting split by construction and is
        optimistic everywhere else - 4.21% against a 1% target on unseen
        normal drilling here. Returns the flag rate actually achieved on
        ``frame``, which should land on ``target_rate``.
        """
        rate = self.contamination if target_rate is None else target_rate
        scores = self.score(frame).dropna()
        if scores.empty:
            return float("nan")
        self.threshold_ = float(np.quantile(scores, 1.0 - rate))
        self.calibrated_on = len(scores)
        return float((scores > self.threshold_).mean())

    def score(self, frame: pd.DataFrame) -> pd.Series:
        """Anomaly score per row; NaN where the channel vector is incomplete."""
        if self.model_ is None:
            raise RuntimeError("IsolationForestDetector has not been fitted")
        result = pd.Series(np.nan, index=frame.index, name="iforest_score")
        complete = frame[self.columns].notna().all(axis=1)
        if not complete.any():
            return result
        scaled = self.scaler_.transform(frame.loc[complete, self.columns])
        result.loc[complete] = -self.model_.score_samples(scaled[self.columns])
        return result

    def flag(self, frame: pd.DataFrame) -> pd.Series:
        """True where the score exceeds the training threshold."""
        scores = self.score(frame)
        return (scores > self.threshold_).fillna(value=False).rename("iforest_flag")
