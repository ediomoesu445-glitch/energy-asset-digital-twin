"""Chronological train/test splitting, per well.

CLAUDE.md rule 2: never a random split. A random split lets a model see
Tuesday and Thursday while predicting Wednesday, which on a decline curve is
almost interpolation: every metric inflates and none of it survives contact
with a real forecast.

The split is made **per wellbore**, because the wells came on stream years
apart (F-12 in 2008, F-11 in 2013) and one field-wide cutoff date would put
whole wells entirely in train or entirely in test.

The cut is placed on a *date*, not a row index: everything strictly before the
cutoff is train, everything from the cutoff onward is test. That way a date
appearing on several rows can never straddle the boundary, and the guarantee
``max(train date) < min(test date)`` holds exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd

DEFAULT_WELL_COLUMN = "NPD_WELL_BORE_NAME"
DEFAULT_DATE_COLUMN = "DATEPRD"


class SplitError(RuntimeError):
    """Raised when a split cannot be made safely."""


@dataclass
class Split:
    """A chronological train/test split."""

    train: pd.DataFrame
    test: pd.DataFrame
    cutoffs: pd.DataFrame
    well_column: str = DEFAULT_WELL_COLUMN
    date_column: str = DEFAULT_DATE_COLUMN

    @property
    def n_train(self) -> int:
        return len(self.train)

    @property
    def n_test(self) -> int:
        return len(self.test)

    def is_chronological(self) -> bool:
        """Whether every well's test rows follow all of its train rows."""
        for well, train_group in self.train.groupby(self.well_column, dropna=False):
            test_group = self.test[self.test[self.well_column] == well]
            if test_group.empty:
                continue
            if train_group[self.date_column].max() >= test_group[self.date_column].min():
                return False
        return True

    def summary(self) -> pd.DataFrame:
        """Per-well row counts and date ranges on each side of the cut."""
        rows = []
        wells = pd.unique(
            pd.concat([self.train[self.well_column], self.test[self.well_column]])
        )
        for well in wells:
            tr = self.train[self.train[self.well_column] == well]
            te = self.test[self.test[self.well_column] == well]
            rows.append(
                {
                    self.well_column: well,
                    "n_train": len(tr),
                    "n_test": len(te),
                    "train_start": tr[self.date_column].min() if len(tr) else pd.NaT,
                    "train_end": tr[self.date_column].max() if len(tr) else pd.NaT,
                    "test_start": te[self.date_column].min() if len(te) else pd.NaT,
                    "test_end": te[self.date_column].max() if len(te) else pd.NaT,
                }
            )
        return pd.DataFrame(rows).sort_values(self.well_column).reset_index(drop=True)


def _cutoff_by_rows(dates: pd.Series, test_size: float) -> pd.Timestamp:
    n_test = max(1, int(round(len(dates) * test_size)))
    n_test = min(n_test, len(dates) - 1)
    return dates.iloc[len(dates) - n_test]


def _cutoff_by_time(dates: pd.Series, test_size: float) -> pd.Timestamp:
    first, last = dates.iloc[0], dates.iloc[-1]
    return first + (last - first) * (1.0 - test_size)


def chronological_split(
    frame: pd.DataFrame,
    *,
    test_size: float = 0.2,
    well_column: str = DEFAULT_WELL_COLUMN,
    date_column: str = DEFAULT_DATE_COLUMN,
    strategy: Literal["rows", "time"] = "rows",
    min_train_rows: int = 1,
) -> Split:
    """Split each well's history chronologically.

    Args:
        frame: Rows carrying a well column and a datetime column.
        test_size: Fraction held out from the end of each well's record.
        well_column: Column identifying the wellbore.
        date_column: Datetime column defining the ordering.
        strategy: ``"rows"`` holds out the last ``test_size`` of each well's
            *rows*; ``"time"`` holds out the last ``test_size`` of each well's
            *elapsed calendar span*. They differ whenever a well has gaps,
            "rows" keeps test sizes balanced, "time" keeps the horizon
            comparable across wells.
        min_train_rows: Refuse to produce a split leaving a well with fewer
            training rows than this.

    Returns:
        A :class:`Split` whose ``train`` and ``test`` frames preserve the input
        columns and are sorted by well then date.

    Raises:
        SplitError: If ``test_size`` is out of range, the date column is not
            datetime, or a well would be left with too little training data.
    """
    if not 0.0 < test_size < 1.0:
        raise SplitError(f"test_size must be in (0, 1), got {test_size!r}")
    for column in (well_column, date_column):
        if column not in frame.columns:
            raise SplitError(f"Column {column!r} not in frame. Columns: {list(frame.columns)}")
    if not pd.api.types.is_datetime64_any_dtype(frame[date_column]):
        raise SplitError(
            f"{date_column!r} must be datetime, got {frame[date_column].dtype}. "
            "Parse it during ingestion rather than here."
        )

    pick = _cutoff_by_rows if strategy == "rows" else _cutoff_by_time
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    cutoffs: list[dict[str, object]] = []

    for well, group in frame.groupby(well_column, dropna=False, sort=True):
        ordered = group.sort_values(date_column)
        dates = ordered[date_column]
        if len(ordered) < 2:
            raise SplitError(f"Well {well!r} has {len(ordered)} row(s); cannot split.")

        cutoff = pick(dates, test_size)
        train = ordered[dates < cutoff]
        test = ordered[dates >= cutoff]

        if len(train) < min_train_rows:
            raise SplitError(
                f"Well {well!r} would keep only {len(train)} training rows "
                f"(minimum {min_train_rows}). Lower test_size or drop the well."
            )

        train_parts.append(train)
        test_parts.append(test)
        cutoffs.append({well_column: well, "cutoff": cutoff, "n_train": len(train),
                        "n_test": len(test)})

    empty = frame.iloc[0:0]
    return Split(
        train=pd.concat(train_parts).reset_index(drop=True) if train_parts else empty,
        test=pd.concat(test_parts).reset_index(drop=True) if test_parts else empty,
        cutoffs=pd.DataFrame(cutoffs),
        well_column=well_column,
        date_column=date_column,
    )
