"""LSTM over multivariate sequences, Keras 3 on the PyTorch backend.

Unlike the XGBoost model this does not consume the engineered lag columns. It
builds its own windows straight from the raw channels (target plus operating
drivers) because feeding lags of lags into a recurrent net is redundant: the
recurrence *is* the lag structure.

**The model predicts a change, not a level.** Fitting the level directly was
tried and failed in an instructive way: the network tracked the shape well
(correlation +0.88 with the truth, +0.92 with lag-1) but sat a constant 1.8x
above it, scoring R² -3.4 while a single multiplicative rescale would have
lifted it to +0.35. That is a calibration failure, and the cure is to remove
the level from the learning problem altogether. The target is

    delta_t = log1p(y_t) - log1p(y_{t-1})

which is stationary across a well that declines by an order of magnitude, and
predictions are reconstructed by anchoring on the last known value:

    y_hat_t = expm1(log1p(y_{t-1}) + delta_hat_t)

One-step anchors on the observed previous day; multi-step anchors on its own
previous prediction, so error compounds honestly.

Three things are fitted train-only, per CLAUDE.md rule 5: the feature scaler,
the delta scaler, and the median used to impute driver gaps. That last matters
more than it sounds: after sensor-zero cleaning, 15/9-F-12's downhole pressure
is ~61% NaN on the training split, and a median computed across train and
hold-out together would leak the hold-out level into every imputed row.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.scaling import fit_scaler
from src.forecasting.base import DATE, TARGET, Forecaster, Regime

DEFAULT_WINDOW = 30
DELTA = "_delta"


def _import_keras():
    """Import Keras with the torch backend.

    TensorFlow publishes no cp314 wheel, so the backend must be torch. This is
    set before the first Keras import; afterwards the choice is baked in.
    """
    os.environ.setdefault("KERAS_BACKEND", "torch")
    import keras

    return keras


class LSTMForecaster(Forecaster):
    """Sequence model over target and driver channels, predicting log-changes."""

    name = "lstm"
    regimes = (Regime.ONE_STEP, Regime.MULTI_STEP)

    def __init__(
        self,
        channels: list[str],
        *,
        window: int = DEFAULT_WINDOW,
        units: int = 64,
        dropout: float = 0.2,
        epochs: int = 60,
        batch_size: int = 64,
        patience: int = 8,
        validation_fraction: float = 0.1,
        delta_quantile: float = 0.01,
        random_state: int = 0,
    ) -> None:
        super().__init__()
        # The target leads the channel list so it can be recovered by position.
        self.channels = [TARGET, *[c for c in channels if c != TARGET]]
        self.window = window
        self.units = units
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.validation_fraction = validation_fraction
        # Tail fraction trimmed from each end of the training delta
        # distribution when bounding a single recursive step.
        self.delta_quantile = delta_quantile
        self.random_state = random_state

        self.model_ = None
        self._feature_scaler = None
        self._delta_scaler = None
        self._medians: pd.Series | None = None
        self._tail: np.ndarray | None = None
        self._tail_log: np.ndarray | None = None
        self._frozen_drivers: np.ndarray | None = None
        self._delta_bounds: tuple[float, float] | None = None
        self._log_ceiling: float | None = None

    # -- preparation -------------------------------------------------------

    def _impute(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Forward-fill, then fall back to the training median."""
        assert self._medians is not None
        block = frame[self.channels].apply(pd.to_numeric, errors="coerce")
        return block.ffill().fillna(self._medians).fillna(0.0)

    def _prepare(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return scaled channels and the unscaled log1p target.

        The target channel is put on a log1p scale before scaling: daily oil
        spans three orders of magnitude and declines multiplicatively, so a
        linear scale collapses the whole late-life range into a narrow band.
        """
        block = self._impute(frame)
        log_target = np.log1p(block[TARGET].clip(lower=0.0).to_numpy(float))
        block = block.copy()
        block[TARGET] = log_target
        scaled = self._feature_scaler.transform(block)[self.channels].to_numpy(float)
        return scaled, log_target

    def _windows(self, scaled: np.ndarray, deltas: np.ndarray):
        """Window ``i`` spans rows ``i .. i+w-1`` and predicts the change at ``i+w``."""
        n = len(scaled) - self.window
        if n <= 0:
            raise ValueError(
                f"Need more than {self.window} rows to build sequences, got {len(scaled)}"
            )
        x = np.stack([scaled[i : i + self.window] for i in range(n)])
        y = deltas[self.window :]
        return x, y

    # -- fitting -----------------------------------------------------------

    def fit(self, train: pd.DataFrame) -> LSTMForecaster:
        keras = _import_keras()
        keras.utils.set_random_seed(self.random_state)

        ordered = train.sort_values(DATE)
        raw = ordered[self.channels].apply(pd.to_numeric, errors="coerce")
        self._medians = raw.median()

        block = self._impute(ordered)
        log_target = np.log1p(block[TARGET].clip(lower=0.0).to_numpy(float))
        block = block.copy()
        block[TARGET] = log_target

        self._feature_scaler = fit_scaler(block, self.channels, kind="standard")
        scaled = self._feature_scaler.transform(block)[self.channels].to_numpy(float)

        deltas = np.diff(log_target, prepend=log_target[0])
        delta_frame = pd.DataFrame({DELTA: deltas})
        self._delta_scaler = fit_scaler(delta_frame, [DELTA], kind="standard")
        scaled_deltas = self._delta_scaler.transform(delta_frame)[DELTA].to_numpy(float)

        x, y = self._windows(scaled, scaled_deltas)
        split_at = max(1, int(len(x) * (1.0 - self.validation_fraction)))

        self.model_ = keras.Sequential(
            [
                keras.layers.Input(shape=(self.window, len(self.channels))),
                keras.layers.LSTM(self.units),
                keras.layers.Dropout(self.dropout),
                keras.layers.Dense(1),
            ]
        )
        self.model_.compile(optimizer="adam", loss="mse")
        self.model_.fit(
            x[:split_at],
            y[:split_at],
            # Chronological validation tail: never a random shuffle.
            validation_data=(x[split_at:], y[split_at:]) if split_at < len(x) else None,
            epochs=self.epochs,
            batch_size=self.batch_size,
            shuffle=False,
            verbose=0,
            callbacks=[
                keras.callbacks.EarlyStopping(
                    monitor="val_loss" if split_at < len(x) else "loss",
                    patience=self.patience,
                    restore_best_weights=True,
                )
            ],
        )

        # The envelope that keeps the recursion from running away. Both bounds
        # come from training data only.
        #
        # A one-day move is clipped to the range this well actually moved in a
        # day; the accumulated level is clipped to the highest rate it ever
        # produced, and to zero below. Without these the forecast diverged
        # spectacularly - RMSE 3.49e9 on 15/9-F-1 C - because the model
        # predicts a *change* and any small positive bias compounds over 90
        # recursions, while the inflated value is fed back as the target
        # channel, pushing the network further outside the distribution it was
        # fitted on and enlarging the next step. A pure feedback loop.
        #
        # Clipping the level is the load-bearing half: for a declining well a
        # forecast above its historical maximum is never right, so the ceiling
        # is physical rather than arbitrary.
        self._delta_bounds = (
            float(np.quantile(deltas, self.delta_quantile)),
            float(np.quantile(deltas, 1.0 - self.delta_quantile)),
        )
        self._log_ceiling = float(np.max(log_target))

        self._tail = scaled[-self.window :]
        self._tail_log = log_target[-self.window :]
        self._frozen_drivers = scaled[-1].copy()
        self._fitted = True
        return self

    # -- prediction --------------------------------------------------------

    def _unscale_delta(self, values: np.ndarray) -> np.ndarray:
        assert self._delta_scaler is not None
        frame = pd.DataFrame({DELTA: np.asarray(values, dtype=float).ravel()})
        return self._delta_scaler.inverse_transform(frame)[DELTA].to_numpy()

    @staticmethod
    def _reconstruct(anchor_log: np.ndarray, delta: np.ndarray) -> np.ndarray:
        return np.clip(np.nan_to_num(np.expm1(anchor_log + delta), nan=0.0), 0.0, None)

    def predict_one_step(self, future: pd.DataFrame) -> np.ndarray:
        """Each hold-out day predicted from the ``window`` real days before it."""
        self._require_fitted()
        assert self._tail is not None and self._tail_log is not None

        scaled, log_target = self._prepare(future.sort_values(DATE))
        padded = np.vstack([self._tail, scaled])
        padded_log = np.concatenate([self._tail_log, log_target])

        count = len(padded) - self.window
        x = np.stack([padded[i : i + self.window] for i in range(count)])
        deltas = self._unscale_delta(self.model_.predict(x, verbose=0))
        # Row i+window is anchored on the observed value at i+window-1.
        anchors = padded_log[self.window - 1 : self.window - 1 + count]
        return self._reconstruct(anchors, deltas)

    def forecast(self, horizon: int, future: pd.DataFrame | None = None) -> np.ndarray:
        """Recursive multi-step. Never reads ``future``'s target column."""
        self._require_fitted()
        assert self._tail is not None and self._tail_log is not None
        assert self._frozen_drivers is not None

        buffer = self._tail.copy()
        anchor_log = float(self._tail_log[-1])
        predictions = np.empty(horizon, dtype=float)

        for step in range(horizon):
            scaled_delta = float(
                self.model_.predict(buffer[np.newaxis, ...], verbose=0)[0, 0]
            )
            delta = float(self._unscale_delta(np.array([scaled_delta]))[0])
            if self._delta_bounds is not None:
                low, high = self._delta_bounds
                delta = min(max(delta, low), high)
            anchor_log = anchor_log + delta
            if self._log_ceiling is not None:
                anchor_log = min(max(anchor_log, 0.0), self._log_ceiling)
            predictions[step] = np.clip(np.expm1(anchor_log), 0.0, None)

            # Feed the prediction back as the target channel, drivers frozen.
            next_row = self._frozen_drivers.copy()
            # Scale the new target through the fitted scaler. A full labelled
            # row is built so sklearn sees the feature names it was fitted on;
            # only column 0 (the target) is read back.
            probe = pd.DataFrame(
                [[anchor_log] * len(self.channels)], columns=self.channels
            )
            next_row[0] = self._feature_scaler.scaler.transform(probe)[0, 0]
            buffer = np.vstack([buffer[1:], next_row])

        return np.nan_to_num(predictions, nan=0.0, posinf=0.0)

    def save(self, directory) -> None:
        self._require_fitted()
        path = Path(directory) / f"{self.name}.keras"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model_.save(str(path))
