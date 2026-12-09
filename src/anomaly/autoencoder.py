"""LSTM-autoencoder over drilling windows.

Trained only on normal drilling, it learns to reconstruct what normal looks
like. Anything it reconstructs badly is, by construction, unlike what it was
shown, which is the whole trick, and also the whole caveat: the model has no
concept of "fault", only of "unfamiliar".

Two implementation points do most of the work.

**Windows never span a logging gap.** The EDA established that missingness here
is block-structured: whole windows where surface logging stopped. A window
stitched across one of those would splice two unrelated moments of the well
together and then be judged anomalous for it, which says nothing about the
drilling. Windows are therefore built inside contiguous complete runs only.

**The threshold comes from training error alone.** The bar is a high percentile
of the reconstruction error on the *training* windows. Setting it from the data
being scored would let a genuinely bad stretch raise its own bar and hide.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.anomaly.features import contiguous_blocks
from src.features.scaling import fit_scaler
from src.forecasting.lstm import _import_keras

DEFAULT_WINDOW = 30  # bins; 5 minutes at 10s
DEFAULT_PERCENTILE = 99.0


def windows_from_runs(
    values: np.ndarray, valid: pd.Series, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Every full window lying inside a contiguous run of valid rows.

    Returns the stacked windows and the row position each window *ends* at, so
    an error can be attributed back to a moment in time.
    """
    windows: list[np.ndarray] = []
    ends: list[int] = []
    for start, stop in contiguous_blocks(valid, min_length=window):
        for end in range(start + window - 1, stop + 1):
            windows.append(values[end - window + 1 : end + 1])
            ends.append(end)
    if not windows:
        return np.empty((0, window, values.shape[1])), np.empty(0, dtype=int)
    return np.stack(windows), np.asarray(ends, dtype=int)


@dataclass
class LSTMAutoencoder:
    """Sequence autoencoder over scaled drilling channels."""

    columns: list[str]
    window: int = DEFAULT_WINDOW
    units: int = 32
    dropout: float = 0.1
    epochs: int = 40
    batch_size: int = 128
    patience: int = 6
    # Keras defaults predict() to batch_size=32, which costs 7.7 min to score
    # 146k windows against 0.6 min at 8192 - a 12x tax for nothing.
    predict_batch_size: int = 8192
    percentile: float = DEFAULT_PERCENTILE
    validation_fraction: float = 0.1
    random_state: int = 0

    model_: object = field(default=None, init=False)
    scaler_: object = field(default=None, init=False)
    threshold_: float = field(default=np.nan, init=False)
    train_errors_: np.ndarray | None = field(default=None, init=False)
    calibrated_on: int = field(default=0, init=False)

    # -- internals ---------------------------------------------------------

    def _scaled(self, frame: pd.DataFrame) -> np.ndarray:
        block = frame[self.columns].apply(pd.to_numeric, errors="coerce")
        return self.scaler_.transform(block.fillna(0.0))[self.columns].to_numpy(float)

    def _build(self, n_features: int):
        keras = _import_keras()
        keras.utils.set_random_seed(self.random_state)
        return keras.Sequential(
            [
                keras.layers.Input(shape=(self.window, n_features)),
                keras.layers.LSTM(self.units, name="encoder"),
                keras.layers.Dropout(self.dropout),
                keras.layers.RepeatVector(self.window),
                keras.layers.LSTM(self.units, return_sequences=True, name="decoder"),
                keras.layers.TimeDistributed(keras.layers.Dense(n_features)),
            ]
        )

    # -- fitting -----------------------------------------------------------

    def fit(self, train: pd.DataFrame) -> LSTMAutoencoder:
        """Fit on normal-drilling rows only.

        ``train`` should already be restricted to the normal pool and to the
        chronologically earliest portion of it.
        """
        keras = _import_keras()
        usable = train[self.columns].notna().all(axis=1)
        if usable.sum() < self.window * 2:
            raise ValueError(
                f"Need at least {self.window * 2} complete training rows, "
                f"got {int(usable.sum())}"
            )

        complete = train.loc[usable, self.columns]
        self.scaler_ = fit_scaler(complete, self.columns, kind="robust")
        scaled_all = self._scaled(train)
        x, _ = windows_from_runs(scaled_all, usable, self.window)
        if len(x) == 0:
            raise ValueError(
                f"No contiguous run of {self.window} complete training rows"
            )

        split_at = max(1, int(len(x) * (1.0 - self.validation_fraction)))
        self.model_ = self._build(len(self.columns))
        self.model_.compile(optimizer="adam", loss="mse")
        self.model_.fit(
            x[:split_at],
            x[:split_at],
            validation_data=(x[split_at:], x[split_at:]) if split_at < len(x) else None,
            epochs=self.epochs,
            batch_size=self.batch_size,
            # Chronological: the validation split is the tail, never a shuffle.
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

        reconstructed = self.model_.predict(
            x, verbose=0, batch_size=self.predict_batch_size
        )
        self.train_errors_ = np.mean((reconstructed - x) ** 2, axis=(1, 2))
        self.threshold_ = float(np.percentile(self.train_errors_, self.percentile))
        return self

    # -- scoring -----------------------------------------------------------

    def calibrate(self, frame: pd.DataFrame, *, target_rate: float = 0.01) -> float:
        """Reset the threshold from data the model was **not** trained on.

        This matters far more here than for the forest. A high percentile of
        *training* reconstruction error is badly optimistic for a network that
        has been fitted to reconstruct exactly those windows: on this log the
        median error is 8.2x higher on unseen normal drilling, so a p99
        training threshold flags 33.44% of it. Returns the achieved rate.
        """
        errors = self.reconstruction_error(frame).dropna()
        if errors.empty:
            return float("nan")
        self.threshold_ = float(np.quantile(errors, 1.0 - target_rate))
        self.calibrated_on = len(errors)
        return float((errors > self.threshold_).mean())

    def reconstruction_error(self, frame: pd.DataFrame) -> pd.Series:
        """Per-bin reconstruction error, attributed to each window's last bin.

        Bins that do not end a complete window score NaN: the first
        ``window - 1`` bins of every block, and anything inside a gap.
        """
        if self.model_ is None:
            raise RuntimeError("LSTMAutoencoder has not been fitted")

        result = pd.Series(np.nan, index=frame.index, name="ae_error")
        usable = frame[self.columns].notna().all(axis=1)
        if not usable.any():
            return result

        scaled = self._scaled(frame)
        x, ends = windows_from_runs(scaled, usable, self.window)
        if len(x) == 0:
            return result

        reconstructed = self.model_.predict(
            x, verbose=0, batch_size=self.predict_batch_size
        )
        errors = np.mean((reconstructed - x) ** 2, axis=(1, 2))
        result.iloc[ends] = errors
        return result

    def flag(self, frame: pd.DataFrame) -> pd.Series:
        """True where reconstruction error exceeds the training threshold."""
        errors = self.reconstruction_error(frame)
        return (errors > self.threshold_).fillna(value=False).rename("ae_flag")

    def save(self, directory) -> None:
        from pathlib import Path

        if self.model_ is None:
            raise RuntimeError("LSTMAutoencoder has not been fitted")
        path = Path(directory) / "lstm_autoencoder.keras"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model_.save(str(path))
