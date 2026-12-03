"""Composite well health index, 0-100, with a green/amber/red status.

A single number rolling up several indicators is only defensible if the
arithmetic is visible, so every band below is stated explicitly and anchored to
values measured from this field rather than picked to look reasonable:

============  =========================================================
water cut     Field norm is 0.60-0.64 (F-12 0.599, F-14 0.644, F-11
              0.487 over life), so 0.65 scores 50 and 0.95 (nearly
              watered out) scores 0.
GOR           Field norm is 146-152 Sm3/Sm3 across F-11/12/14, so 200
              still scores 100 and 800 scores 0. **Read this one with
              care.** Volve's gas is back-allocated from a field total in
              proportion to oil, not measured per well: on 2015-06-30 the
              five producers report 142.5771, 142.5791, 142.5794, 142.5799
              and 142.5799, a spread of 0.002%. GOR therefore tracks
              field-wide gas breakthrough over time, but carries no
              per-well information and can never explain why one well
              differs from another. It keeps the smallest weight for that
              reason.
uptime        Per-well means run 0.56-0.93, so 0.95 scores 100, 0.70
              scores 50, 0.30 scores 0.
forecast      The one-step XGBoost model's own MAE is ~10% of the test
deviation     mean, so anything within -10% scores 100; only shortfall
              is penalised, never over-performance.
anomaly       Scored 0-1 by src.anomaly, whose flag threshold is 0.50
              and whose observed maximum on F-9A was 0.829.
============  =========================================================

Weights sum to 1.0 and are renormalised across whichever indicators are
actually available, so a well with no anomaly feed is not silently marked down
for the absence.

Three rule-based caps sit on top of the weighted score. They exist because
some conditions should bound the status regardless of how good everything else
looks: a shut-in well is not green because its water cut is excellent.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

GREEN = "green"
AMBER = "amber"
RED = "red"

GREEN_THRESHOLD = 75.0
AMBER_THRESHOLD = 50.0


@dataclass(frozen=True)
class Band:
    """Piecewise-linear mapping of an indicator onto 0-100.

    ``best`` scores 100, ``mid`` scores 50, ``worst`` scores 0, with linear
    interpolation between and clamping outside, so the sub-score is always in
    [0, 100] by construction, whatever the input.
    """

    best: float
    mid: float
    worst: float
    higher_is_better: bool
    description: str = ""

    def score(self, value: float | None) -> float:
        """Map a value onto [0, 100]; NaN in, NaN out."""
        if value is None:
            return math.nan
        number = float(value)
        if math.isnan(number):
            return math.nan
        if math.isinf(number):
            number = self.best if number > 0 and self.higher_is_better else self.worst

        if self.higher_is_better:
            xp = [self.worst, self.mid, self.best]
            fp = [0.0, 50.0, 100.0]
        else:
            xp = [self.best, self.mid, self.worst]
            fp = [100.0, 50.0, 0.0]
        return float(np.interp(number, xp, fp))


#: Indicator -> band. See the module docstring for where each anchor comes from.
INDICATOR_BANDS: dict[str, Band] = {
    "uptime": Band(
        best=0.95, mid=0.70, worst=0.30, higher_is_better=True,
        description="fraction of the period on stream",
    ),
    "water_cut": Band(
        best=0.30, mid=0.65, worst=0.95, higher_is_better=False,
        description="water / (oil + water)",
    ),
    "gor": Band(
        best=200.0, mid=400.0, worst=800.0, higher_is_better=False,
        description="produced gas-oil ratio, Sm3/Sm3",
    ),
    "forecast_deviation": Band(
        best=-0.10, mid=-0.30, worst=-0.60, higher_is_better=True,
        description="signed shortfall against forecast; over-performance is not penalised",
    ),
    "anomaly": Band(
        best=0.20, mid=0.50, worst=0.80, higher_is_better=False,
        description="combined anomaly score from src.anomaly",
    ),
}

#: Contribution of each indicator to the composite. Sums to 1.0.
INDICATOR_WEIGHTS: dict[str, float] = {
    "uptime": 0.30,
    "forecast_deviation": 0.25,
    "water_cut": 0.20,
    "anomaly": 0.15,
    "gor": 0.10,
}


@dataclass
class HealthReport:
    """The composite, its parts, and why it landed where it did."""

    index: float
    status: str
    components: dict[str, float] = field(default_factory=dict)
    weights_used: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    capped: bool = False

    def __str__(self) -> str:
        parts = ", ".join(f"{k}={v:.0f}" for k, v in sorted(self.components.items()))
        return f"{self.status.upper()} {self.index:.1f}/100 ({parts})"


def _as_number(value: float | None) -> float | None:
    """Usable float, or None for anything missing or not finite."""
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


def _cap_status(status: str, ceiling: str) -> str:
    order = [RED, AMBER, GREEN]
    return order[min(order.index(status), order.index(ceiling))]


def classify(index: float) -> str:
    """Green at 75+, amber at 50+, red below."""
    if math.isnan(index):
        return RED
    if index >= GREEN_THRESHOLD:
        return GREEN
    if index >= AMBER_THRESHOLD:
        return AMBER
    return RED


def health_index(
    indicators: dict[str, float | None],
    *,
    weights: dict[str, float] | None = None,
    bands: dict[str, Band] | None = None,
    anomaly_flagged: bool = False,
) -> HealthReport:
    """Roll indicators up into a 0-100 index and a status.

    Args:
        indicators: Indicator name -> value. Unknown names are ignored;
            missing or NaN indicators drop out and their weight is
            redistributed.
        anomaly_flagged: Whether the anomaly detector raised a flag for this
            period, which caps the status at amber independently of the score.

    Returns:
        A :class:`HealthReport`. ``index`` is NaN only when no indicator at all
        could be scored, in which case the status is red: an unmonitored well
        is not a healthy one.
    """
    weights = weights or INDICATOR_WEIGHTS
    bands = bands or INDICATOR_BANDS

    components: dict[str, float] = {}
    used: dict[str, float] = {}
    for name, band in bands.items():
        weight = float(weights.get(name, 0.0))
        if weight <= 0:
            continue
        score = band.score(indicators.get(name))
        if math.isnan(score):
            continue
        components[name] = score
        used[name] = weight

    reasons: list[str] = []
    if not used:
        return HealthReport(
            index=math.nan, status=RED, reasons=["no indicators available to score"]
        )

    total_weight = sum(used.values())
    index = sum(components[name] * used[name] for name in used) / total_weight
    index = float(min(max(index, 0.0), 100.0))
    status = classify(index)

    # -- rule-based caps ---------------------------------------------------
    capped = False
    uptime_value = _as_number(indicators.get("uptime"))
    if uptime_value is not None and uptime_value <= 0.0:
        status, capped = _cap_status(status, RED), True
        reasons.append("shut in for the whole period")
    elif uptime_value is not None and uptime_value < 0.5:
        status, capped = _cap_status(status, AMBER), True
        reasons.append(f"on stream only {100 * uptime_value:.0f}% of the period")

    water_value = _as_number(indicators.get("water_cut"))
    if water_value is not None and water_value >= 0.95:
        status, capped = _cap_status(status, RED), True
        reasons.append(f"water cut {water_value:.2f} - effectively watered out")

    if anomaly_flagged:
        status, capped = _cap_status(status, AMBER), True
        reasons.append("anomaly detector raised a flag in this period")

    missing = [name for name in bands if name not in components and weights.get(name, 0) > 0]
    if missing:
        reasons.append(f"not scored (weight redistributed): {', '.join(sorted(missing))}")

    return HealthReport(
        index=index,
        status=status,
        components=components,
        weights_used={name: weight / total_weight for name, weight in used.items()},
        reasons=reasons,
        capped=capped,
    )
