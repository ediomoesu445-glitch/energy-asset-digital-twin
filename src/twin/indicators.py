"""Scalar condition indicators for one wellbore.

``src.features.production.add_kpis`` computes water cut, GOR and uptime over a
whole frame, for EDA and model features. The twin needs the same three
quantities for a *single* live record, which is a different shape of problem,
so these are the scalar counterparts.

Two implementations of one definition is exactly the drift CLAUDE.md warns
about, so ``tests/test_twin.py::test_scalar_kpis_match_the_frame_versions``
asserts the two agree numerically on the same data. If someone changes the
water-cut definition in one place, that test fails.

Conventions, all shared with the frame version:

* a zero denominator yields NaN, never infinity: a day that produced no
  liquid has no meaningful water cut,
* uptime is clipped to [0, 1], covering the 20 real rows that report 25
  on-stream hours (a daylight-saving artefact).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

FULL_DAY_HOURS = 24.0


def _finite(value: float | None) -> float | None:
    """None for anything that is not a usable number."""
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) or math.isinf(number) else number


def water_cut(oil: float | None, water: float | None) -> float:
    """Water fraction of total liquid: ``water / (oil + water)``.

    Returns NaN when no liquid was produced.
    """
    oil_value, water_value = _finite(oil), _finite(water)
    if oil_value is None or water_value is None:
        return math.nan
    liquid = oil_value + water_value
    if liquid <= 0:
        return math.nan
    return water_value / liquid


def gas_oil_ratio(gas: float | None, oil: float | None) -> float:
    """Produced GOR: ``gas / oil``, in Sm3 gas per Sm3 oil.

    Returns NaN on a day with no oil, where the ratio is undefined rather
    than infinite.

    Note:
        On Volve this is a *field* ratio wearing a well's name. Gas is
        back-allocated in proportion to oil, so all producers report the same
        GOR to within 0.002% on any given day. It is informative about the
        field over time and uninformative about one well against another.
    """
    gas_value, oil_value = _finite(gas), _finite(oil)
    if gas_value is None or oil_value is None or oil_value <= 0:
        return math.nan
    return gas_value / oil_value


def uptime(on_stream_hrs: float | None) -> float:
    """Fraction of the day on stream, clipped to [0, 1]."""
    hours = _finite(on_stream_hrs)
    if hours is None:
        return math.nan
    return min(max(hours / FULL_DAY_HOURS, 0.0), 1.0)


def on_stream_efficiency(hours: Sequence[float | None]) -> float:
    """Uptime across several periods: on-stream hours over calendar hours.

    Missing entries count as zero hours, matching the frame-level rule that an
    unreported day is not evidence of production.
    """
    values = list(hours)
    if not values:
        return math.nan
    total = sum((_finite(hour) or 0.0) for hour in values)
    return min(max(total / (FULL_DAY_HOURS * len(values)), 0.0), 1.0)


def forecast_deviation(actual: float | None, predicted: float | None) -> float:
    """Signed relative deviation: ``(actual - predicted) / predicted``.

    Negative means the well is underperforming its forecast, which is the
    direction worth alarming on. NaN when there is no usable forecast.
    """
    actual_value, predicted_value = _finite(actual), _finite(predicted)
    if actual_value is None or predicted_value is None or predicted_value <= 0:
        return math.nan
    return (actual_value - predicted_value) / predicted_value


def productivity_index(
    rate: float | None,
    reservoir_pressure: float | None,
    flowing_pressure: float | None,
) -> float:
    """Rate per unit drawdown, the classic well-deliverability indicator.

    NaN unless the drawdown is positive; a non-positive drawdown means the
    pressures are miscalibrated or the well is shut in, and either way the
    number would be meaningless.
    """
    rate_value = _finite(rate)
    reservoir = _finite(reservoir_pressure)
    flowing = _finite(flowing_pressure)
    if rate_value is None or reservoir is None or flowing is None:
        return math.nan
    drawdown = reservoir - flowing
    if drawdown <= 0:
        return math.nan
    return rate_value / drawdown
