"""Time, injected rather than imported.

Every wait the replay engine performs goes through a ``Clock``. In production
that is :class:`RealClock` and delegates to the standard library; in tests it is
:class:`FakeClock`, which records what it was *asked* to sleep and returns
immediately.

That indirection is the reason "does playback respect the speed setting?" can
be a deterministic assertion (compare ``clock.total_slept`` against
``simulated_span / speed`` and be done) rather than a wall-clock measurement
that is slow when it passes and flaky when it fails.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    """Everything the engine needs to know about time."""

    def monotonic(self) -> float:
        """Seconds from an arbitrary origin, never going backwards."""

    def sleep(self, seconds: float) -> None:
        """Wait. A non-positive duration must return immediately."""


class RealClock:
    """Wall-clock time."""

    def monotonic(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)

    def __repr__(self) -> str:
        return "<RealClock>"


@dataclass
class FakeClock:
    """A clock that only pretends, and keeps the receipts.

    Virtual time advances by exactly what was requested, so a test can assert
    on the *intended* pacing without spending it.
    """

    now: float = 0.0
    slept: list[float] = field(default_factory=list)

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        if seconds <= 0:
            # Recorded as a zero so the count of waits matches the count of
            # gaps; same-timestamp ticks should show up as a zero-length wait,
            # not vanish.
            self.slept.append(0.0)
            return
        self.slept.append(float(seconds))
        self.now += float(seconds)

    @property
    def total_slept(self) -> float:
        return float(sum(self.slept))

    @property
    def n_waits(self) -> int:
        return len(self.slept)

    def reset(self) -> None:
        self.now = 0.0
        self.slept.clear()

    def __repr__(self) -> str:
        return f"<FakeClock now={self.now:.3f}s waits={len(self.slept)}>"
