"""Lag and rolling-window features.

Every function here groups by wellbore and sorts by date before shifting, so a
lag never reaches across a well boundary and pick up another well's history.

The subtle part is the rolling windows. ``series.rolling(7).mean()`` at row *t*
includes row *t*. For a driver that is fine; for the **target** it is leakage
wearing a moving average as a disguise: the model gets 1/7th of the answer
handed to it. Every rolling feature here is therefore shifted by one period
*before* the window is applied, so a window labelled *t* is computed strictly
from rows up to *t-1*. ``shift=0`` is available for the rare case where a
genuinely exogenous, known-in-advance driver is being summarised, and it is
never the default.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

DEFAULT_WELL_COLUMN = "NPD_WELL_BORE_NAME"
DEFAULT_DATE_COLUMN = "DATEPRD"


def add_lags(
    frame: pd.DataFrame,
    columns: Sequence[str],
    lags: Sequence[int],
    *,
    well_column: str = DEFAULT_WELL_COLUMN,
    date_column: str = DEFAULT_DATE_COLUMN,
) -> pd.DataFrame:
    """Add ``{column}_lag{n}`` for each column and each lag.

    Args:
        frame: Source rows.
        columns: Columns to lag. Missing ones are skipped silently so a caller
            can pass a superset of what a given well actually reports.
        lags: Positive lag periods, in rows within a well.

    Raises:
        ValueError: If any lag is not strictly positive; a zero or negative
            lag would expose the present or the future.
    """
    if any(lag < 1 for lag in lags):
        raise ValueError(f"lags must all be >= 1, got {list(lags)}")

    result = frame.sort_values([well_column, date_column]).copy()
    grouped = result.groupby(well_column, dropna=False, sort=False)
    new_columns: dict[str, pd.Series] = {}
    for column in columns:
        if column not in result.columns:
            continue
        for lag in lags:
            new_columns[f"{column}_lag{lag}"] = grouped[column].shift(lag)
    if new_columns:
        result = pd.concat([result, pd.DataFrame(new_columns, index=result.index)], axis=1)
    return result


def add_rolling(
    frame: pd.DataFrame,
    columns: Sequence[str],
    windows: Sequence[int],
    *,
    stats: Sequence[str] = ("mean", "std"),
    shift: int = 1,
    min_periods: int | None = None,
    well_column: str = DEFAULT_WELL_COLUMN,
    date_column: str = DEFAULT_DATE_COLUMN,
) -> pd.DataFrame:
    """Add ``{column}_roll{window}_{stat}`` features.

    Args:
        frame: Source rows.
        columns: Columns to summarise; missing ones are skipped.
        windows: Window lengths in rows.
        stats: Any reduction ``pandas.core.window.Rolling`` supports.
        shift: Periods to shift before windowing. The default of 1 excludes the
            current row, which is what keeps a target's rolling mean from
            leaking. Set to 0 only for a driver known ahead of time.
        min_periods: Passed to ``rolling``; defaults to the window length, so
            partially-filled leading windows come out NaN rather than being
            computed from one or two points.

    Raises:
        ValueError: If ``shift`` is negative or a window is not positive.
    """
    if shift < 0:
        raise ValueError(f"shift must be >= 0, got {shift}")
    if any(window < 1 for window in windows):
        raise ValueError(f"windows must all be >= 1, got {list(windows)}")

    result = frame.sort_values([well_column, date_column]).copy()
    grouped = result.groupby(well_column, dropna=False, sort=False)
    new_columns: dict[str, pd.Series] = {}

    for column in columns:
        if column not in result.columns:
            continue
        base = grouped[column].shift(shift)
        # Re-group the shifted series so windows still respect well boundaries.
        regrouped = base.groupby(result[well_column], dropna=False, sort=False)
        for window in windows:
            roller = regrouped.rolling(
                window, min_periods=window if min_periods is None else min_periods
            )
            for stat in stats:
                values = getattr(roller, stat)()
                # rolling on a groupby yields a MultiIndex; drop the well level.
                new_columns[f"{column}_roll{window}_{stat}"] = values.reset_index(
                    level=0, drop=True
                )
    if new_columns:
        result = pd.concat([result, pd.DataFrame(new_columns, index=result.index)], axis=1)
    return result


def lag_column_names(columns: Sequence[str], lags: Sequence[int]) -> list[str]:
    """The names :func:`add_lags` would create."""
    return [f"{column}_lag{lag}" for column in columns for lag in lags]


def rolling_column_names(
    columns: Sequence[str],
    windows: Sequence[int],
    stats: Sequence[str] = ("mean", "std"),
) -> list[str]:
    """The names :func:`add_rolling` would create."""
    return [
        f"{column}_roll{window}_{stat}"
        for column in columns
        for window in windows
        for stat in stats
    ]
