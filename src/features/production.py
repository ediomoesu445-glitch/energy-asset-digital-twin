"""On-stream masking, shut-in detection and per-well summaries.

This lives in ``src/`` rather than the EDA notebook because forecasting needs
exactly the same masking rules the EDA uses. A model fitted on days the well
was shut in learns the shut-in, not the decline: ``BORE_OIL_VOL`` is a daily
*volume*, so a day with ``ON_STREAM_HRS = 6`` is not a low-rate day, it is a
quarter-length day. Rate normalisation and shut-in exclusion have to happen in
one place or training and scoring will drift apart.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import pandas as pd

DEFAULT_WELL_COLUMN = "NPD_WELL_BORE_NAME"
DEFAULT_DATE_COLUMN = "DATEPRD"
DEFAULT_ON_STREAM_COLUMN = "ON_STREAM_HRS"
FULL_DAY_HOURS = 24.0

OIL_COLUMN = "BORE_OIL_VOL"
GAS_COLUMN = "BORE_GAS_VOL"
WATER_COLUMN = "BORE_WAT_VOL"


def add_on_stream_flags(
    daily: pd.DataFrame,
    *,
    on_stream_column: str = DEFAULT_ON_STREAM_COLUMN,
    threshold: float = 0.0,
) -> pd.DataFrame:
    """Add ``uptime_fraction``, ``is_on_stream`` and ``is_shut_in`` columns.

    A null ``ON_STREAM_HRS`` is treated as zero hours, i.e. shut in. That is
    the conservative reading: an unreported day is not evidence of production.
    """
    frame = daily.copy()
    hours = pd.to_numeric(frame[on_stream_column], errors="coerce")
    frame["on_stream_hrs_filled"] = hours.fillna(0.0)
    frame["uptime_fraction"] = (frame["on_stream_hrs_filled"] / FULL_DAY_HOURS).clip(0.0, 1.0)
    frame["is_on_stream"] = frame["on_stream_hrs_filled"] > threshold
    frame["is_shut_in"] = ~frame["is_on_stream"]
    return frame


def add_daily_rates(
    daily: pd.DataFrame,
    *,
    on_stream_column: str = DEFAULT_ON_STREAM_COLUMN,
    volume_columns: tuple[str, ...] = (OIL_COLUMN, GAS_COLUMN, WATER_COLUMN),
) -> pd.DataFrame:
    """Convert daily volumes into per-producing-hour rates.

    Volumes are divided by hours actually on stream, so a half-day of downtime
    no longer looks like a halving of deliverability. Rows with zero on-stream
    hours yield NaN rather than infinity.
    """
    frame = add_on_stream_flags(daily, on_stream_column=on_stream_column)
    hours = frame["on_stream_hrs_filled"].where(frame["on_stream_hrs_filled"] > 0)
    for column in volume_columns:
        if column in frame.columns:
            frame[f"{column}_per_hr"] = pd.to_numeric(frame[column], errors="coerce") / hours
    return frame


def summarise_on_stream(
    daily: pd.DataFrame,
    *,
    well_column: str = DEFAULT_WELL_COLUMN,
    on_stream_column: str = DEFAULT_ON_STREAM_COLUMN,
) -> pd.DataFrame:
    """Per-well on-stream versus off-stream day counts."""
    frame = add_on_stream_flags(daily, on_stream_column=on_stream_column)
    grouped = frame.groupby(well_column, dropna=False)
    summary = grouped.agg(
        n_days=("is_on_stream", "size"),
        n_on_stream=("is_on_stream", "sum"),
        n_shut_in=("is_shut_in", "sum"),
        n_partial=("uptime_fraction", lambda s: int(((s > 0) & (s < 1)).sum())),
        mean_uptime_pct=("uptime_fraction", lambda s: round(100.0 * s.mean(), 1)),
    ).reset_index()
    summary["shut_in_pct"] = (100.0 * summary["n_shut_in"] / summary["n_days"]).round(1)
    return summary.sort_values(well_column).reset_index(drop=True)


def find_shut_in_periods(
    daily: pd.DataFrame,
    *,
    date_column: str = DEFAULT_DATE_COLUMN,
    well_column: str = DEFAULT_WELL_COLUMN,
    on_stream_column: str = DEFAULT_ON_STREAM_COLUMN,
    min_days: int = 1,
) -> pd.DataFrame:
    """Contiguous runs of shut-in days, one row per run.

    Runs shorter than ``min_days`` are dropped, which is how you separate
    routine one-day outages from real interventions.
    """
    frame = add_on_stream_flags(daily, on_stream_column=on_stream_column)
    records: list[dict[str, object]] = []

    for well, group in frame.groupby(well_column, dropna=False):
        ordered = group.sort_values(date_column)
        blocks = (ordered["is_shut_in"] != ordered["is_shut_in"].shift()).cumsum()
        for _, run in ordered[ordered["is_shut_in"]].groupby(blocks):
            records.append(
                {
                    well_column: well,
                    "start": run[date_column].min(),
                    "end": run[date_column].max(),
                    "n_days": len(run),
                }
            )

    result = pd.DataFrame(records, columns=[well_column, "start", "end", "n_days"])
    if result.empty:
        return result
    result = result[result["n_days"] >= min_days]
    return result.sort_values([well_column, "start"]).reset_index(drop=True)


def find_calendar_gaps(
    daily: pd.DataFrame,
    *,
    date_column: str = DEFAULT_DATE_COLUMN,
    well_column: str = DEFAULT_WELL_COLUMN,
    min_days: int = 1,
) -> pd.DataFrame:
    """Dates absent from a well's record entirely.

    Distinct from a shut-in: a shut-in day is reported with zero hours, a
    calendar gap has no row at all. Resampling silently invents the former from
    the latter, so they must be told apart before any model sees the series.
    """
    records: list[dict[str, object]] = []
    for well, group in daily.groupby(well_column, dropna=False):
        ordered = group.sort_values(date_column)
        dates = pd.to_datetime(ordered[date_column])
        deltas = dates.diff().dt.days
        for position, delta in deltas.items():
            if pd.notna(delta) and delta > 1:
                previous = dates.shift().loc[position]
                records.append(
                    {
                        well_column: well,
                        "gap_start": previous + pd.Timedelta(days=1),
                        "gap_end": dates.loc[position] - pd.Timedelta(days=1),
                        "n_missing_days": int(delta) - 1,
                    }
                )

    result = pd.DataFrame(
        records, columns=[well_column, "gap_start", "gap_end", "n_missing_days"]
    )
    if result.empty:
        return result
    result = result[result["n_missing_days"] >= min_days]
    return result.sort_values([well_column, "gap_start"]).reset_index(drop=True)


def well_summary(
    daily: pd.DataFrame,
    *,
    date_column: str = DEFAULT_DATE_COLUMN,
    well_column: str = DEFAULT_WELL_COLUMN,
    on_stream_column: str = DEFAULT_ON_STREAM_COLUMN,
) -> pd.DataFrame:
    """Per-well summary statistics, including share of total field oil."""
    frame = add_on_stream_flags(daily, on_stream_column=on_stream_column)
    grouped = frame.groupby(well_column, dropna=False)

    summary = grouped.agg(
        first_date=(date_column, "min"),
        last_date=(date_column, "max"),
        n_days=(date_column, "size"),
        n_on_stream=("is_on_stream", "sum"),
        oil_sm3=(OIL_COLUMN, "sum"),
        gas_sm3=(GAS_COLUMN, "sum"),
        water_sm3=(WATER_COLUMN, "sum"),
        peak_daily_oil=(OIL_COLUMN, "max"),
    ).reset_index()

    total_oil = summary["oil_sm3"].sum()
    summary["oil_share_pct"] = (
        (100.0 * summary["oil_sm3"] / total_oil).round(1) if total_oil else 0.0
    )
    on_stream_only = frame[frame["is_on_stream"]]
    mean_when_on = on_stream_only.groupby(well_column, dropna=False)[OIL_COLUMN].mean()
    summary["mean_daily_oil_on_stream"] = (
        summary[well_column].map(mean_when_on).round(1)
    )
    return summary.sort_values("oil_sm3", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------
# Forecasting feature set
# --------------------------------------------------------------------------

TARGET_COLUMN = "BORE_OIL_VOL"

#: Operating-condition drivers admitted as model inputs. These are settings and
#: sensor readings, not co-produced volumes.
FORECAST_DRIVERS: tuple[str, ...] = (
    "ON_STREAM_HRS",
    "AVG_DOWNHOLE_PRESSURE",
    "AVG_DOWNHOLE_TEMPERATURE",
    "AVG_CHOKE_SIZE_P",
    "AVG_WHP_P",
    "AVG_WHT_P",
    "AVG_ANNULUS_PRESS",
)

#: CLAUDE.md rule 3. Co-produced volumes, measured by the same separator test
#: that produces the oil figure and therefore unknown until the day is closed.
LEAKAGE_COLUMNS: tuple[str, ...] = ("BORE_GAS_VOL", "BORE_WAT_VOL", "BORE_WI_VOL")

#: KPIs computed *from* the leakage columns. water_cut contains BORE_WAT_VOL
#: and GOR contains BORE_GAS_VOL, so letting either into the feature matrix
#: would reintroduce the exact leak LEAKAGE_COLUMNS exists to block. They are
#: reporting metrics for the twin dashboard, not model inputs.
LEAKAGE_DERIVED_COLUMNS: tuple[str, ...] = ("water_cut", "gor")


class LeakageError(RuntimeError):
    """Raised when a banned column reaches the feature matrix."""


def assert_no_leakage(columns: Iterable[str]) -> None:
    """Fail if any feature is, or is derived from, a co-produced volume.

    Catches the raw columns, anything lagged or rolled from them
    (``BORE_GAS_VOL_lag1``), and the derived KPIs.
    """
    banned = {*LEAKAGE_COLUMNS, *LEAKAGE_DERIVED_COLUMNS}
    offenders = sorted(
        {
            column
            for column in columns
            for stem in banned
            if column == stem or column.startswith(f"{stem}_")
        }
    )
    if offenders:
        raise LeakageError(
            "Co-produced volumes may not be used to predict oil "
            f"(CLAUDE.md rule 3). Offending features: {offenders}"
        )


def add_kpis(
    daily: pd.DataFrame,
    *,
    on_stream_column: str = DEFAULT_ON_STREAM_COLUMN,
) -> pd.DataFrame:
    """Add ``water_cut``, ``gor`` and ``uptime``.

    Reporting KPIs for the digital twin and the EDA. ``water_cut`` and ``gor``
    are deliberately NOT admitted to the oil-forecasting feature matrix; see
    :data:`LEAKAGE_DERIVED_COLUMNS`.

    Zero denominators yield NaN rather than infinity: a day that produced no
    liquid has no meaningful water cut, and a day with no oil has no GOR.
    """
    frame = daily.copy()

    def numeric(column: str) -> pd.Series | None:
        # frame.get() on a missing column returns None, but pd.to_numeric(None)
        # yields a scalar nan rather than None, which then fails on .where().
        if column not in frame.columns:
            return None
        return pd.to_numeric(frame[column], errors="coerce")

    oil = numeric(OIL_COLUMN)
    gas = numeric(GAS_COLUMN)
    water = numeric(WATER_COLUMN)

    if oil is not None and water is not None:
        liquid = oil + water
        frame["water_cut"] = water / liquid.where(liquid > 0)
    if oil is not None and gas is not None:
        frame["gor"] = gas / oil.where(oil > 0)
    if on_stream_column in frame.columns:
        hours = pd.to_numeric(frame[on_stream_column], errors="coerce")
        # Clipped: 20 rows report 25 hours (a daylight-saving artefact).
        frame["uptime"] = (hours / FULL_DAY_HOURS).clip(0.0, 1.0)
    return frame


def build_production_features(
    daily: pd.DataFrame,
    *,
    target: str = TARGET_COLUMN,
    drivers: Sequence[str] = FORECAST_DRIVERS,
    target_lags: Sequence[int] = (1, 2, 3, 7),
    driver_lags: Sequence[int] = (1,),
    rolling_windows: Sequence[int] = (7, 30),
    include_contemporaneous_drivers: bool = True,
    clean_sensor_zeros: bool = True,
    well_column: str = DEFAULT_WELL_COLUMN,
    date_column: str = DEFAULT_DATE_COLUMN,
) -> tuple[pd.DataFrame, list[str]]:
    """Assemble the oil-forecasting design matrix.

    Built as an **allowlist**: the feature set is exactly the drivers, their
    lags, the target's own lags and shifted rolling statistics, and ``uptime``.
    Nothing else can reach the matrix, so a co-produced volume cannot arrive by
    accident. :func:`assert_no_leakage` then re-checks the result, because a
    belt is cheap and this is the rule most expensive to get wrong.

    The target's own history is legitimate: yesterday's oil is known when
    forecasting today, and every decline-curve and ARIMA model depends on it.

    Args:
        include_contemporaneous_drivers: Keep today's driver readings as
            features. Sound for a nowcast or an explanatory fit. For a genuine
            multi-step forecast set this False: tomorrow's downhole pressure
            is no more known than tomorrow's oil, and leaving it in builds a
            model that cannot actually be run forward.
        clean_sensor_zeros: Blank the exact zeros that the downhole gauges use
            as a missing marker. On 15/9-F-12 that is 60.7% of the training
            split; left in, the model learns a dead gauge. See
            :func:`src.features.quality.replace_sensor_zeros`.

    Returns:
        ``(frame, feature_columns)``. The frame keeps the identifier columns,
        the target and the engineered features; ``feature_columns`` lists only
        what a model should be handed.
    """
    from src.features.lags import add_lags, add_rolling
    from src.features.quality import replace_sensor_zeros

    frame = replace_sensor_zeros(daily) if clean_sensor_zeros else daily
    frame = add_kpis(frame)
    present_drivers = [column for column in drivers if column in frame.columns]

    frame = add_lags(
        frame, [target], target_lags, well_column=well_column, date_column=date_column
    )
    frame = add_rolling(
        frame,
        [target],
        rolling_windows,
        shift=1,
        well_column=well_column,
        date_column=date_column,
    )
    if driver_lags:
        frame = add_lags(
            frame,
            present_drivers,
            driver_lags,
            well_column=well_column,
            date_column=date_column,
        )

    features: list[str] = []
    if include_contemporaneous_drivers:
        features.extend(present_drivers)
    features.extend(f"{target}_lag{lag}" for lag in target_lags)
    features.extend(
        f"{target}_roll{window}_{stat}"
        for window in rolling_windows
        for stat in ("mean", "std")
    )
    features.extend(
        f"{driver}_lag{lag}" for driver in present_drivers for lag in driver_lags
    )
    if "uptime" in frame.columns:
        features.append("uptime")

    features = [column for column in dict.fromkeys(features) if column in frame.columns]
    assert_no_leakage(features)
    return frame, features
