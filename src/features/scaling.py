"""Scalers fitted on the training split only.

CLAUDE.md rule 5. Fitting a scaler on the full series leaks the test period's
mean and variance into training, a mild leak that is easy to miss and that
quietly flatters every metric. The API here makes the mistake awkward to make:
:func:`fit_scaler` takes one frame and nothing else, and
:func:`scale_split` is the only function that touches both sides, fitting on
``split.train`` and merely applying to ``split.test``.

Scikit-learn's scalers treat NaN as missing (disregarded when fitting,
preserved through transform) so sparse driver columns need no imputation
before scaling.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import pandas as pd
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

from src.features.splits import Split

ScalerKind = Literal["standard", "minmax", "robust"]

_SCALERS = {
    "standard": StandardScaler,
    "minmax": MinMaxScaler,
    "robust": RobustScaler,
}


class ScalingError(RuntimeError):
    """Raised when a scaler is asked to do something unsound."""


@dataclass
class FittedScaler:
    """A scaler bound to the columns and the row count it was fitted on."""

    scaler: object
    columns: list[str]
    kind: str
    n_fit_rows: int

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted scaling. Never refits."""
        missing = [column for column in self.columns if column not in frame.columns]
        if missing:
            raise ScalingError(f"Frame is missing scaled columns: {missing}")
        result = frame.copy()
        result[self.columns] = self.scaler.transform(frame[self.columns])
        return result

    def inverse_transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Undo the scaling, for reporting predictions in physical units."""
        result = frame.copy()
        result[self.columns] = self.scaler.inverse_transform(frame[self.columns])
        return result


def fit_scaler(
    train: pd.DataFrame,
    columns: Sequence[str],
    *,
    kind: ScalerKind = "standard",
) -> FittedScaler:
    """Fit a scaler on training rows only.

    Args:
        train: The training split. Passing anything else defeats the purpose.
        columns: Numeric columns to scale.
        kind: ``"standard"``, ``"minmax"`` or ``"robust"``. Robust is the
            better default on this data if outliers have not been cleaned,
            the drilling log carries negative torque and 2000 m/h ROP.

    Raises:
        ScalingError: If a column is absent or non-numeric, or the frame is
            empty.
    """
    if kind not in _SCALERS:
        raise ScalingError(f"Unknown scaler kind {kind!r}; choose from {sorted(_SCALERS)}")
    if train.empty:
        raise ScalingError("Cannot fit a scaler on an empty training frame")

    columns = list(columns)
    missing = [column for column in columns if column not in train.columns]
    if missing:
        raise ScalingError(f"Columns absent from training frame: {missing}")
    non_numeric = [
        column for column in columns if not pd.api.types.is_numeric_dtype(train[column])
    ]
    if non_numeric:
        raise ScalingError(f"Refusing to scale non-numeric columns: {non_numeric}")

    scaler = _SCALERS[kind]()
    scaler.fit(train[columns])
    return FittedScaler(
        scaler=scaler, columns=columns, kind=kind, n_fit_rows=len(train)
    )


def scale_split(
    split: Split,
    columns: Sequence[str],
    *,
    kind: ScalerKind = "standard",
) -> tuple[Split, FittedScaler]:
    """Fit on ``split.train``, apply to both sides.

    Returns:
        A new :class:`Split` with both frames scaled, and the fitted scaler so
        predictions can be returned to physical units later.
    """
    fitted = fit_scaler(split.train, columns, kind=kind)
    scaled = Split(
        train=fitted.transform(split.train),
        test=fitted.transform(split.test) if not split.test.empty else split.test,
        cutoffs=split.cutoffs,
        well_column=split.well_column,
        date_column=split.date_column,
    )
    return scaled, fitted
