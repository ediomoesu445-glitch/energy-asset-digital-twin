"""Channel selection for the wide drilling log.

The F-9 A export carries 237 curves, most near-empty, with several aliases for
the same physical measurement (five hookload curves, five standpipe-pressure
curves). Naming one column by hand hardcodes this one file; resolving by
pattern plus observed missingness survives a different export and documents
why a particular curve won.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import pandas as pd

#: Logical channel -> case-insensitive regex matched against the curve name.
DEFAULT_CHANNEL_PATTERNS: dict[str, str] = {
    "hookload": r"hookload|hook load|weight on hook",
    "standpipe_pressure": r"standpipe|^spp",
    "surface_torque": r"surface torque",
    "rop": r"rate of penetration",
    "rpm": r"rpm|rotary speed",
    "mud_flow": r"flow pumps|mud flow",
    "measured_depth": r"^total depth$|^measured depth$|^hole depth",
    "bit_depth": r"^bit depth$",
    "tvd": r"^total vertical depth$",
}


def resolve_channels(
    columns: pd.DataFrame,
    missingness: pd.DataFrame,
    *,
    patterns: dict[str, str] | None = None,
    max_missing_pct: float = 100.0,
) -> pd.DataFrame:
    """Pick, per logical channel, the matching curve with the least missingness.

    Args:
        columns: The ``drilling_columns`` metadata table.
        missingness: The ``drilling_missingness`` table.
        patterns: Channel name -> regex. Defaults to
            :data:`DEFAULT_CHANNEL_PATTERNS`.
        max_missing_pct: Reject candidates emptier than this.

    Returns:
        One row per resolved channel: channel, column_name, curve, unit,
        missing_pct. Channels with no surviving candidate are omitted.
    """
    patterns = patterns or DEFAULT_CHANNEL_PATTERNS
    merged = columns.merge(missingness, on="column_name", how="inner")
    merged = merged[merged["missing_pct"] <= max_missing_pct]

    rows = []
    for channel, pattern in patterns.items():
        matches = merged[
            merged["curve"].str.lower().str.contains(pattern, regex=True, na=False)
        ]
        if matches.empty:
            continue
        best = matches.sort_values(["missing_pct", "column_name"]).iloc[0]
        rows.append(
            {
                "channel": channel,
                "column_name": best["column_name"],
                "curve": best["curve"],
                "unit": best["unit"],
                "missing_pct": best["missing_pct"],
            }
        )
    return pd.DataFrame(
        rows, columns=["channel", "column_name", "curve", "unit", "missing_pct"]
    )


def channel_map(resolved: pd.DataFrame) -> dict[str, str]:
    """Convert a :func:`resolve_channels` result into channel -> column."""
    return dict(zip(resolved["channel"], resolved["column_name"], strict=True))


# --------------------------------------------------------------------------
# Filling the sparse channels
# --------------------------------------------------------------------------
#
# Strategy, and why it is not simply `.ffill()`:
#
# A null in a WITSML export means "this curve was not sampled at this instant",
# not "the quantity was absent". The file interleaves several logging systems
# at different rates into one 3.9-second grid, so a curve sampled every 30 s
# shows ~87% nulls purely from interleaving. Carrying the last reading forward
# across those small gaps recovers the real signal.
#
# What makes a blanket ffill wrong here is the *other* kind of null. The EDA
# missingno matrix showed block-structured missingness: horizontal bands where
# every curve stops at once, i.e. the surface system was down or the string was
# out of hole for hours. Forward-filling across one of those invents a flat
# line of fabricated constant readings lasting hours, which an anomaly detector
# will then confidently score as "normal", the worst possible outcome for a
# module whose whole job is spotting the abnormal.
#
# So every fill is bounded by elapsed time, not by row count:
#
#   * ffill        - for state-like channels that genuinely hold their value
#                    between samples (mud density, bit depth while static,
#                    hookload while in slips). Bounded by `max_gap`.
#   * interpolate  - for continuously-varying channels sampled slower than the
#                    grid (temperatures, mud pit volumes). Bounded by the gap
#                    between the two *enclosing* valid samples, so a short
#                    interpolation is allowed and a long one is not.
#
# Anything beyond `max_gap` stays null and is handled downstream by segmenting
# the log, never by imputation.

DEFAULT_MAX_GAP = pd.Timedelta("5min")


def fill_sparse_channels(
    frame: pd.DataFrame,
    *,
    index_column: str,
    columns: Sequence[str] | None = None,
    method: Literal["ffill", "interpolate"] = "ffill",
    max_gap: pd.Timedelta = DEFAULT_MAX_GAP,
) -> pd.DataFrame:
    """Fill short sampling gaps, leaving logging blackouts null.

    Args:
        frame: Drilling rows, ordered by ``index_column``.
        index_column: The timestamp column bounding the fills.
        columns: Channels to fill; defaults to every numeric column except the
            index.
        method: ``"ffill"`` carries the last reading forward. ``"interpolate"``
            interpolates linearly in time between enclosing samples.
        max_gap: Longest span a fill may cross. Gaps wider than this are left
            as NaN so downstream code can segment on them.

    Returns:
        A copy with the chosen columns filled.

    Raises:
        ValueError: If ``index_column`` is absent or not datetime.
    """
    if index_column not in frame.columns:
        raise ValueError(f"index_column {index_column!r} not in frame")
    if not pd.api.types.is_datetime64_any_dtype(frame[index_column]):
        raise ValueError(f"{index_column!r} must be datetime to bound fills by time")

    result = frame.copy()
    timestamps = result[index_column]
    if columns is None:
        columns = [
            column
            for column in result.columns
            if column != index_column and pd.api.types.is_numeric_dtype(result[column])
        ]

    for column in columns:
        if column not in result.columns:
            continue
        series = result[column]
        valid = series.notna()
        if not valid.any():
            continue

        previous_valid = timestamps.where(valid).ffill()
        if method == "ffill":
            filled = series.ffill()
            within = (timestamps - previous_valid) <= max_gap
        else:
            next_valid = timestamps.where(valid).bfill()
            filled = (
                series.set_axis(timestamps)
                .interpolate(method="time", limit_area="inside")
                .set_axis(series.index)
            )
            within = (next_valid - previous_valid) <= max_gap
        result[column] = filled.where(within)

    return result


def fill_report(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """How much each channel gained from filling."""
    rows = []
    for column in before.columns:
        if column not in after.columns or not pd.api.types.is_numeric_dtype(before[column]):
            continue
        n_before = int(before[column].notna().sum())
        n_after = int(after[column].notna().sum())
        rows.append(
            {
                "column_name": column,
                "n_before": n_before,
                "n_after": n_after,
                "n_filled": n_after - n_before,
                "pct_missing_before": round(100.0 * (1 - n_before / len(before)), 2),
                "pct_missing_after": round(100.0 * (1 - n_after / len(after)), 2),
            }
        )
    return pd.DataFrame(rows).sort_values("n_filled", ascending=False).reset_index(drop=True)
