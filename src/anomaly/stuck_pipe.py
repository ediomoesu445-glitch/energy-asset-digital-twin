"""The classic stuck-pipe signature.

As pack-off or differential sticking develops, three things move together:

* **surface torque rises**: the string is dragging in the hole,
* **rate of penetration goes flat or falls**: the bit stops making hole,
* **standpipe pressure rises**: the annulus is restricting flow.

The value of the signature is that all three must move *at once*. Torque alone
rises on a formation change; ROP alone falls at a bit dull; SPP alone rises
when a nozzle plugs. Their conjunction is what points at the string.

That conjunction is encoded as a **geometric mean** of the three normalised
slope terms rather than a sum. A sum lets one large term carry the score on its
own; a geometric mean collapses to zero the moment any single term is absent,
which is exactly the specificity the signature is worth having for.

This detector needs all three channels and therefore runs only inside the
Tier-B blocks (~15.7% of the log, 12 contiguous stretches).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Slope window in bins. At 10s bins, 30 bins is five minutes, long enough to
#: ignore connection transients, short enough to catch a developing pack-off.
DEFAULT_SLOPE_WINDOW = 30

TORQUE = "surface_torque"
ROP = "rop"
SPP = "standpipe_pressure"


def rolling_slope(series: pd.Series, window: int = DEFAULT_SLOPE_WINDOW) -> pd.Series:
    """Least-squares slope over a trailing window, in units per bin.

    Because the x values within a window are always ``0..window-1``, the
    least-squares slope reduces to a fixed-kernel convolution:

        slope = sum((x_i - x_bar) * y_i) / sum((x_i - x_bar)^2)

    The denominator is constant, so only the numerator varies, a correlation
    of the series against a centred ramp. That runs ~460x faster than a
    rolling ``apply`` (12.9s vs 0.03s over 163,928 rows) and is arithmetically
    identical, NaN placement included: any window containing a NaN yields NaN
    through the convolution for free.
    """
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    x = np.arange(window, dtype=float)
    centred = x - x.mean()
    x_var = float((centred**2).sum())
    if x_var == 0 or len(values) < window:
        return pd.Series(np.nan, index=series.index)

    kernel = centred[::-1] / x_var
    out = np.full(len(values), np.nan)
    out[window - 1 :] = np.convolve(values, kernel, mode="valid")
    return pd.Series(out, index=series.index)


def _normalise(slope: pd.Series, bounds: tuple[float, float], sign: float) -> pd.Series:
    """Map a slope onto [0, 1] with a dead zone at normal-drilling levels.

    The dead zone is the point. Normalising by a single scale gives ordinary
    measurement noise a term of ~0.3 (random slopes are negative half the time
    and positive the other half) and three such terms multiply to something
    non-trivial. A rising-torque-only segment then scored 0.97, which is
    precisely the false positive the geometric mean was supposed to prevent.

    ``floor`` is how steep this well's slopes get during normal drilling, so
    anything at or below it scores zero and only genuinely unusual movement
    contributes.
    """
    floor, ceiling = bounds
    if not (np.isfinite(floor) and np.isfinite(ceiling)) or ceiling <= floor:
        return pd.Series(0.0, index=slope.index)
    directed = sign * slope
    return ((directed - floor) / (ceiling - floor)).clip(lower=0.0, upper=1.0).fillna(0.0)


def _normalise_positive(slope: pd.Series, bounds: tuple[float, float]) -> pd.Series:
    """Rising slope scores above zero; falling or flat scores zero."""
    return _normalise(slope, bounds, sign=1.0)


def _normalise_negative(slope: pd.Series, bounds: tuple[float, float]) -> pd.Series:
    """Falling slope scores above zero; rising or flat scores zero."""
    return _normalise(slope, bounds, sign=-1.0)


def slope_scales(
    train: pd.DataFrame,
    *,
    window: int = DEFAULT_SLOPE_WINDOW,
    floor_quantile: float = 0.95,
    ceiling_multiple: float = 3.0,
) -> dict[str, tuple[float, float]]:
    """``(floor, ceiling)`` per channel, from the training slopes only.

    ``floor`` is a high quantile of the absolute slope during normal drilling,
    the steepest this well ordinarily moves, and nothing below it scores at
    all. ``ceiling`` is a multiple of that, where the term saturates. Both come
    from training data, so a developing anomaly cannot widen the band that is
    supposed to catch it.
    """
    scales: dict[str, tuple[float, float]] = {}
    for column in (TORQUE, ROP, SPP):
        if column not in train.columns:
            continue
        slope = rolling_slope(train[column], window).abs().dropna()
        if slope.empty:
            scales[column] = (np.nan, np.nan)
            continue
        floor = float(slope.quantile(floor_quantile))
        scales[column] = (floor, floor * ceiling_multiple)
    return scales


def stuck_pipe_score(
    frame: pd.DataFrame,
    scales: dict[str, tuple[float, float]],
    *,
    window: int = DEFAULT_SLOPE_WINDOW,
) -> pd.DataFrame:
    """Score the stuck-pipe signature per bin.

    Returns the three slopes, their normalised terms and the geometric-mean
    score in [0, 1]. Bins missing any of the three channels score NaN.
    """
    missing = [c for c in (TORQUE, ROP, SPP) if c not in frame.columns]
    if missing:
        raise KeyError(f"stuck-pipe detection needs {missing} in the frame")

    torque_slope = rolling_slope(frame[TORQUE], window)
    rop_slope = rolling_slope(frame[ROP], window)
    spp_slope = rolling_slope(frame[SPP], window)

    nan_bounds = (np.nan, np.nan)
    torque_term = _normalise_positive(torque_slope, scales.get(TORQUE, nan_bounds))
    rop_term = _normalise_negative(rop_slope, scales.get(ROP, nan_bounds))
    spp_term = _normalise_positive(spp_slope, scales.get(SPP, nan_bounds))

    # Geometric mean: every term must be non-zero for the score to be non-zero.
    score = (torque_term * rop_term * spp_term) ** (1.0 / 3.0)
    complete = frame[[TORQUE, ROP, SPP]].notna().all(axis=1)
    score = score.where(complete)

    return pd.DataFrame(
        {
            "torque_slope": torque_slope,
            "rop_slope": rop_slope,
            "spp_slope": spp_slope,
            "torque_term": torque_term,
            "rop_term": rop_term,
            "spp_term": spp_term,
            "stuck_pipe_score": score,
        }
    )


def stuck_pipe_flag(
    scored: pd.DataFrame,
    *,
    threshold: float = 0.5,
    min_run: int = 6,
) -> pd.Series:
    """Flag sustained signatures only.

    A single bin above threshold is noise; the signature is a developing
    condition, so it must hold for ``min_run`` consecutive bins (one minute at
    10s bins) before it counts.
    """
    above = (scored["stuck_pipe_score"] >= threshold).fillna(value=False)
    if min_run <= 1:
        return above.rename("stuck_pipe_flag")
    sustained = above.rolling(min_run, min_periods=min_run).sum() >= min_run
    # Mark the whole run, not just the bin where it completed.
    flag = sustained.fillna(value=False).astype(bool)
    for shift in range(1, min_run):
        flag = flag | sustained.shift(-shift).fillna(value=False).astype(bool)
    return flag.rename("stuck_pipe_flag")
