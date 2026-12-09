"""Physical-plausibility and timestamp-integrity checks.

Missingness is only half the data-quality story. The other half is values that
are present but cannot be true: negative produced volumes, negative surface
torque, a 25-hour day, a rate of penetration of 2000 m/h. Those pass every
null check and then quietly poison a model, so they get their own pass.

Ranges are deliberately generous: the goal is to catch the physically
impossible, not to second-guess the driller.
"""

from __future__ import annotations

import pandas as pd

#: Logical channel -> (minimum, maximum) plausible value.
PHYSICAL_RANGES: dict[str, tuple[float, float]] = {
    "hookload": (0.0, 500.0),  # kkgf
    "standpipe_pressure": (0.0, 40_000.0),  # kPa
    "surface_torque": (0.0, 100.0),  # kN.m
    "rop": (0.0, 500.0),  # m/h
    "rpm": (0.0, 350.0),  # rpm
    "mud_flow": (0.0, 6_000.0),  # L/min
}

#: Production columns that cannot physically be negative.
NON_NEGATIVE_PRODUCTION: tuple[str, ...] = (
    "BORE_OIL_VOL",
    "BORE_GAS_VOL",
    "BORE_WAT_VOL",
    "BORE_WI_VOL",
    "ON_STREAM_HRS",
)

MAX_ON_STREAM_HOURS = 24.0


def range_violations(
    frame: pd.DataFrame,
    channel_columns: dict[str, str],
    *,
    ranges: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Count values outside the plausible range for each mapped channel.

    Args:
        frame: The data to check.
        channel_columns: Logical channel -> actual column name, as produced by
            :func:`src.features.drilling.channel_map`.
        ranges: Channel -> (low, high). Defaults to :data:`PHYSICAL_RANGES`.

    Returns:
        One row per checked channel with counts below, above and in total.
    """
    ranges = ranges or PHYSICAL_RANGES
    rows = []
    for channel, (low, high) in ranges.items():
        column = channel_columns.get(channel)
        if column is None or column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        present = int(values.notna().sum())
        below = int((values < low).sum())
        above = int((values > high).sum())
        rows.append(
            {
                "channel": channel,
                "column_name": column,
                "n_present": present,
                "n_below": below,
                "n_above": above,
                "n_violating": below + above,
                "pct_violating": round(100.0 * (below + above) / present, 2) if present else 0.0,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "channel",
            "column_name",
            "n_present",
            "n_below",
            "n_above",
            "n_violating",
            "pct_violating",
        ],
    )


def production_violations(
    daily: pd.DataFrame,
    *,
    columns: tuple[str, ...] = NON_NEGATIVE_PRODUCTION,
) -> pd.DataFrame:
    """Count negative values, plus days reporting more than 24 on-stream hours."""
    rows = []
    for column in columns:
        if column not in daily.columns:
            continue
        values = pd.to_numeric(daily[column], errors="coerce")
        negative = int((values < 0).sum())
        over = (
            int((values > MAX_ON_STREAM_HOURS).sum()) if column == "ON_STREAM_HRS" else 0
        )
        rows.append(
            {
                "column_name": column,
                "n_present": int(values.notna().sum()),
                "n_negative": negative,
                "n_over_24h": over,
                "min": values.min(),
                "max": values.max(),
            }
        )
    return pd.DataFrame(
        rows,
        columns=["column_name", "n_present", "n_negative", "n_over_24h", "min", "max"],
    )


def timestamp_integrity(frame: pd.DataFrame, column: str) -> dict[str, int | bool]:
    """Null, duplicate and ordering problems in a timestamp index."""
    series = frame[column]
    ordered = series.dropna()
    return {
        "n_rows": len(series),
        "n_null": int(series.isna().sum()),
        "n_duplicate": int(ordered.duplicated().sum()),
        "is_monotonic": bool(ordered.is_monotonic_increasing),
    }


# --------------------------------------------------------------------------
# Zero used as a missing marker
# --------------------------------------------------------------------------

#: Sensors where an exact 0.0 means "gauge not reporting", not a reading.
#:
#: On 15/9-F-12's training split both of these are 60.7% exact zeros, each with
#: 948 distinct non-zero values: one downhole gauge failing and taking both
#: channels with it. Left as zeros they drag F-12's mean downhole pressure to
#: 80.7 bar against ~230 for every other well, and any model reading that
#: feature learns the gauge fault instead of the reservoir.
#:
#: AVG_WHP_P is deliberately NOT in this list. Its zeros run 1-7% and a
#: wellhead pressure of zero on a shut-in day can be a real measurement, so
#: blanking them would destroy data rather than repair it.
ZERO_AS_MISSING_COLUMNS: tuple[str, ...] = (
    "AVG_DOWNHOLE_PRESSURE",
    "AVG_DOWNHOLE_TEMPERATURE",
)


def replace_sensor_zeros(
    daily: pd.DataFrame,
    *,
    columns: tuple[str, ...] = ZERO_AS_MISSING_COLUMNS,
) -> pd.DataFrame:
    """Replace exact zeros with NaN on sensors that encode missing as zero.

    Returns a copy; columns absent from the frame are skipped.
    """
    frame = daily.copy()
    for column in columns:
        if column in frame.columns:
            values = pd.to_numeric(frame[column], errors="coerce")
            frame[column] = values.where(values != 0.0)
    return frame


def sensor_zero_report(
    daily: pd.DataFrame,
    *,
    columns: tuple[str, ...] = ZERO_AS_MISSING_COLUMNS,
    well_column: str = "NPD_WELL_BORE_NAME",
) -> pd.DataFrame:
    """Share of exact-zero readings per well, for the columns being cleaned."""
    rows = []
    for well, group in daily.groupby(well_column, dropna=False):
        record: dict[str, object] = {well_column: well}
        for column in columns:
            if column not in group.columns:
                continue
            values = pd.to_numeric(group[column], errors="coerce")
            present = int(values.notna().sum())
            record[f"{column}_zero_pct"] = (
                round(100.0 * int((values == 0).sum()) / present, 1) if present else 0.0
            )
        rows.append(record)
    return pd.DataFrame(rows).sort_values(well_column).reset_index(drop=True)


def mask_implausible(
    frame: pd.DataFrame,
    channel_columns: dict[str, str],
    *,
    ranges: dict[str, tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Blank values outside the plausible physical range.

    The counting counterpart of :func:`range_violations`, sharing its
    definition of plausible so a value can never be reported as a violation
    and then survive into a model, or vice versa.

    This matters most for unsupervised anomaly detection. On the F-9A log,
    11.3% of ten-second bins fail these checks: 8.95% of ROP readings exceed
    500 m/h, 6.72% of surface torque is negative. Left in, they are trivially
    the most extreme points in the file and any detector ranks them first,
    producing a lead list made entirely of sensor faults.
    """
    ranges = ranges or PHYSICAL_RANGES
    result = frame.copy()
    for channel, (low, high) in ranges.items():
        column = channel_columns.get(channel)
        if column is None or column not in result.columns:
            continue
        values = pd.to_numeric(result[column], errors="coerce")
        result[column] = values.where((values >= low) & (values <= high))
    return result


# --------------------------------------------------------------------------
# Frozen sensors: values that are present, in range, and stale
# --------------------------------------------------------------------------
#
# The range checks above catch the impossible. They cannot catch a reading that
# is perfectly plausible and simply has not changed for a week.
#
# On the F-9A log, rate of penetration sits in constant runs for 91.3% of its
# non-null bins. The longest holds 42.780 m/h for 182.8 hours while hookload
# takes 18,721 distinct values, bit depth 6,063 and mud flow 464 underneath it.
# Another run holds 185.690 m/h for 34 hours. Every one of those readings is
# inside the 0-500 m/h plausibility band, so range masking leaves them all in
# and a detector then spends its capacity modelling a constant.
#
# A blanket "constant for N samples means stuck" rule would be wrong, and the
# same measurements show why:
#
#   * rpm, mud_flow and wob spend 76-89% of their bins in long runs *at zero*
#     - not rotating, pumps off, no weight on bit. Those are real states, so
#     zero-valued runs are ignored by default.
#   * hole_depth is constant for 89.7% of bins because hole depth does not
#     change while you are not making hole. It is a step function by nature
#     and is deliberately absent from STUCK_CHECK_CHANNELS.
#
# So the check is opt-in per channel, ignores a configurable set of values
# (zero by default), and is bounded by elapsed time rather than sample count -
# a run length counted in rows would mean different things on different grids.

#: Channels where a frozen *non-zero* reading is not physically credible.
#:
#: ROP is the clearest case: a derived rate that should fluctuate continuously
#: while drilling, so any sustained exact repeat is a held register. hole_depth
#: and bit_depth are excluded because staying still is normal for them; rpm,
#: mud_flow and wob are excluded because their long runs sit at zero, which
#: :func:`stuck_value_runs` ignores anyway.
#:
#: mud_density is excluded after looking at it: 49.1% of its bins fall in held
#: runs, but across 121 separate runs rather than a few long ones, which is the
#: signature of a report-on-change feed or a mud programme deliberately holding
#: weight - not a frozen register. Masking half a channel on that evidence
#: would destroy more than it repaired. Pass it explicitly if you disagree.
STUCK_CHECK_CHANNELS: tuple[str, ...] = (
    "rop",
    "hookload",
    "standpipe_pressure",
    "surface_torque",
)

#: A reading that has not moved for this long is treated as held, not measured.
DEFAULT_STUCK_DURATION = pd.Timedelta("30min")

#: Values whose repetition is a real state rather than a fault.
DEFAULT_IGNORE_VALUES: tuple[float, ...] = (0.0,)


def _constant_groups(values: pd.Series, tolerance: float) -> pd.Series:
    """Group id that increments whenever the value changes."""
    if tolerance > 0:
        moved = values.diff().abs() > tolerance
        # A NaN on either side ends the run: a gap is not a continuation.
        boundary = moved | values.isna() | values.shift().isna()
    else:
        boundary = values.ne(values.shift())
    return boundary.cumsum()


def stuck_value_runs(
    series: pd.Series,
    *,
    min_duration: pd.Timedelta = DEFAULT_STUCK_DURATION,
    ignore_values: tuple[float, ...] = DEFAULT_IGNORE_VALUES,
    tolerance: float = 0.0,
) -> pd.DataFrame:
    """Runs where a reading has not changed for at least ``min_duration``.

    Args:
        series: Numeric readings indexed by timestamp.
        min_duration: Shortest run that counts as held.
        ignore_values: Values whose repetition is legitimate. Zero by default,
            because a stopped pump reports zero flow for hours quite correctly.
        tolerance: Treat values within this of each other as unchanged. Zero
            means exact equality, which is what a held register actually does.

    Returns:
        One row per run: value, start, end, duration and bin count, longest
        first.

    Raises:
        ValueError: If the index is not a DatetimeIndex. Duration is the whole
            point, and a positional index cannot express it.
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError(
            "stuck_value_runs needs a DatetimeIndex to measure run duration"
        )
    values = pd.to_numeric(series, errors="coerce")
    ignore = set(ignore_values)

    rows: list[dict[str, object]] = []
    for _, chunk in values.groupby(_constant_groups(values, tolerance), sort=False):
        value = chunk.iloc[0]
        if pd.isna(value) or float(value) in ignore or len(chunk) < 2:
            continue
        duration = chunk.index[-1] - chunk.index[0]
        if duration >= min_duration:
            rows.append(
                {
                    "value": float(value),
                    "start": chunk.index[0],
                    "end": chunk.index[-1],
                    "duration": duration,
                    "n_bins": len(chunk),
                }
            )
    frame = pd.DataFrame(rows, columns=["value", "start", "end", "duration", "n_bins"])
    if frame.empty:
        return frame
    return frame.sort_values("duration", ascending=False).reset_index(drop=True)


def stuck_value_mask(
    series: pd.Series,
    *,
    min_duration: pd.Timedelta = DEFAULT_STUCK_DURATION,
    ignore_values: tuple[float, ...] = DEFAULT_IGNORE_VALUES,
    tolerance: float = 0.0,
    keep_first: bool = True,
) -> pd.Series:
    """Boolean mask, True where a reading is held rather than measured.

    ``keep_first`` leaves the first sample of each run unmasked: the reading
    that *started* the run is presumably real, and only its repetitions are
    stale.
    """
    runs = stuck_value_runs(
        series,
        min_duration=min_duration,
        ignore_values=ignore_values,
        tolerance=tolerance,
    )
    mask = pd.Series(False, index=series.index)
    for _, run in runs.iterrows():
        positions = mask.index.slice_indexer(run["start"], run["end"])
        start = positions.start + 1 if keep_first else positions.start
        mask.iloc[start : positions.stop] = True
    return mask


def mask_stuck_values(
    frame: pd.DataFrame,
    *,
    columns: tuple[str, ...] = STUCK_CHECK_CHANNELS,
    min_duration: pd.Timedelta = DEFAULT_STUCK_DURATION,
    ignore_values: tuple[float, ...] = DEFAULT_IGNORE_VALUES,
    tolerance: float = 0.0,
) -> pd.DataFrame:
    """Blank held readings on the channels where holding is implausible."""
    result = frame.copy()
    for column in columns:
        if column not in result.columns:
            continue
        held = stuck_value_mask(
            result[column],
            min_duration=min_duration,
            ignore_values=ignore_values,
            tolerance=tolerance,
        )
        result[column] = result[column].where(~held)
    return result


def stuck_value_report(
    frame: pd.DataFrame,
    *,
    columns: tuple[str, ...] = STUCK_CHECK_CHANNELS,
    min_duration: pd.Timedelta = DEFAULT_STUCK_DURATION,
    ignore_values: tuple[float, ...] = DEFAULT_IGNORE_VALUES,
) -> pd.DataFrame:
    """How much of each channel is held rather than measured."""
    rows = []
    for column in columns:
        if column not in frame.columns:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        present = int(values.notna().sum())
        runs = stuck_value_runs(
            values, min_duration=min_duration, ignore_values=ignore_values
        )
        held = int(runs["n_bins"].sum()) if not runs.empty else 0
        rows.append(
            {
                "column_name": column,
                "n_present": present,
                "n_runs": len(runs),
                "n_held": held,
                "pct_held": round(100.0 * held / present, 1) if present else 0.0,
                "longest": runs["duration"].iloc[0] if not runs.empty else pd.NaT,
                "longest_value": (
                    runs["value"].iloc[0] if not runs.empty else float("nan")
                ),
            }
        )
    return pd.DataFrame(rows)
