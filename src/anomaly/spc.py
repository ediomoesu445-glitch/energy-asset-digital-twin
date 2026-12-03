"""Statistical process control: the interpretable second opinion.

An LSTM-autoencoder reports that a five-minute window reconstructs badly. That
is a fact about the model, and a drilling engineer is entitled to ask why it
should be believed. A Shewhart or EWMA chart answers in one sentence: "surface
torque sat four standard deviations above its rolling mean for ninety seconds",
naming the channel, the direction and the magnitude.

So SPC is here for corroboration rather than accuracy. Where it agrees with the
autoencoder the lead is easy to defend; where only the autoencoder fires, the
lead needs a closer look before anyone acts on it.

Limits come from the **training** window statistics, not from the stretch being
judged, so an anomaly cannot widen the limits that are supposed to catch it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_WINDOW = 60  # bins
DEFAULT_K = 3.0
DEFAULT_EWMA_SPAN = 60


def rolling_control_chart(
    series: pd.Series,
    *,
    window: int = DEFAULT_WINDOW,
    k: float = DEFAULT_K,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Shewhart chart: rolling mean ± k·σ, computed from the preceding window.

    The window is shifted by one bin so the limits at time *t* are built from
    data strictly before *t*. Without the shift a single large excursion
    inflates its own sigma and hides itself.
    """
    values = pd.to_numeric(series, errors="coerce")
    shifted = values.shift(1)
    periods = min_periods if min_periods is not None else max(window // 2, 2)
    centre = shifted.rolling(window, min_periods=periods).mean()
    sigma = shifted.rolling(window, min_periods=periods).std(ddof=1)

    upper = centre + k * sigma
    lower = centre - k * sigma
    deviation = (values - centre).abs() / sigma.replace(0.0, np.nan)

    return pd.DataFrame(
        {
            "value": values,
            "centre": centre,
            "sigma": sigma,
            "upper": upper,
            "lower": lower,
            "deviation_sigma": deviation,
            "out_of_control": ((values > upper) | (values < lower)).fillna(value=False),
        }
    )


def ewma_chart(
    series: pd.Series,
    *,
    span: int = DEFAULT_EWMA_SPAN,
    k: float = DEFAULT_K,
) -> pd.DataFrame:
    """EWMA chart, which catches small sustained shifts a Shewhart chart misses.

    Stuck pipe rarely announces itself with one large spike; it creeps. An
    exponentially weighted mean accumulates that creep.
    """
    values = pd.to_numeric(series, errors="coerce")
    shifted = values.shift(1)
    centre = shifted.ewm(span=span, min_periods=max(span // 4, 2)).mean()
    sigma = shifted.ewm(span=span, min_periods=max(span // 4, 2)).std(bias=False)

    upper = centre + k * sigma
    lower = centre - k * sigma
    return pd.DataFrame(
        {
            "value": values,
            "ewma": centre,
            "sigma": sigma,
            "upper": upper,
            "lower": lower,
            "out_of_control": ((values > upper) | (values < lower)).fillna(value=False),
        }
    )


def spc_scores(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    window: int = DEFAULT_WINDOW,
    k: float = DEFAULT_K,
    span: int = DEFAULT_EWMA_SPAN,
) -> pd.DataFrame:
    """Run both charts over every channel and summarise.

    Returns per-channel out-of-control flags plus two summaries: the fraction
    of channels out of control, and the largest deviation in sigmas across
    channels.
    """
    result = pd.DataFrame(index=frame.index)
    deviations: list[pd.Series] = []
    flags: list[pd.Series] = []

    for column in columns:
        if column not in frame.columns:
            continue
        shewhart = rolling_control_chart(frame[column], window=window, k=k)
        ewma = ewma_chart(frame[column], span=span, k=k)
        combined = shewhart["out_of_control"] | ewma["out_of_control"]
        result[f"spc_{column}"] = combined
        flags.append(combined)
        deviations.append(shewhart["deviation_sigma"])

    if not flags:
        result["spc_fraction"] = 0.0
        result["spc_max_sigma"] = np.nan
        return result

    result["spc_fraction"] = pd.concat(flags, axis=1).mean(axis=1)
    result["spc_max_sigma"] = pd.concat(deviations, axis=1).max(axis=1)
    return result


def calibrate_spc_threshold(scores: pd.DataFrame, *, target_rate: float = 0.01) -> float:
    """Fraction-of-channels threshold that hits ``target_rate`` on this data.

    Passed calibration data, this puts SPC on the same footing as the other
    detectors instead of a fixed "2 of 6 channels" rule whose flag rate
    depends entirely on how noisy the well happens to be.
    """
    fraction = scores.get("spc_fraction")
    if fraction is None or fraction.dropna().empty:
        return 1.0
    return float(np.quantile(fraction.dropna(), 1.0 - target_rate))


def spc_flag(
    scores: pd.DataFrame,
    *,
    min_channels: int = 2,
    n_channels: int = 6,
    threshold: float | None = None,
) -> pd.Series:
    """Flag a bin when at least ``min_channels`` charts are out of control.

    Requiring agreement across channels is what separates a process excursion
    from one noisy sensor.
    """
    fraction = scores.get("spc_fraction")
    if fraction is None:
        return pd.Series(False, index=scores.index, name="spc_flag")
    if threshold is None:
        threshold = min_channels / max(n_channels, 1)
    return (fraction >= threshold).fillna(value=False).rename("spc_flag")
