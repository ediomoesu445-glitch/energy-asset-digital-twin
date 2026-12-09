"""Where ticks go, and the seam a message bus slots into later.

``ReplayEngine`` knows exactly two things about a destination: it has
``publish(tick)`` and ``close()``. That is the whole ``TickPublisher``
protocol, and it is deliberately small.

The point is substitution. An MQTT or Redis transport is a class with those two
methods:

    class MqttPublisher:
        def __init__(self, client, topic): ...
        def publish(self, tick):
            self.client.publish(f"{self.topic}/{tick.entity_id}", json.dumps(...))
        def close(self):
            self.client.disconnect()

and it is passed at construction. No caller changes, no engine changes, no
consumer changes: the twin still receives ticks through ``TwinPublisher``,
which does not care whether they arrived in-process or over a wire. If a
future transport needs a change to this protocol, that is the signal the
abstraction was drawn in the wrong place.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Protocol, runtime_checkable

from src.streaming.buffer import RollingBuffer
from src.streaming.tick import Tick


@runtime_checkable
class TickPublisher(Protocol):
    """Anywhere a tick can be sent."""

    def publish(self, tick: Tick) -> None: ...

    def close(self) -> None:
        """Release any resources. Must be safe to call more than once."""


class NullPublisher:
    """Discards everything. Useful for timing the engine alone."""

    def publish(self, tick: Tick) -> None:
        return None

    def close(self) -> None:
        return None


class CallbackPublisher:
    """Fans ticks out to plain callables."""

    def __init__(self, *callbacks: Callable[[Tick], None]) -> None:
        self.callbacks = list(callbacks)

    def subscribe(self, callback: Callable[[Tick], None]) -> None:
        self.callbacks.append(callback)

    def publish(self, tick: Tick) -> None:
        for callback in self.callbacks:
            callback(tick)

    def close(self) -> None:
        self.callbacks.clear()


class BufferPublisher:
    """Appends to a rolling buffer the dashboard reads."""

    def __init__(self, buffer: RollingBuffer | None = None) -> None:
        self.buffer = buffer if buffer is not None else RollingBuffer()

    def publish(self, tick: Tick) -> None:
        self.buffer.append(tick)

    def close(self) -> None:
        return None

    def __repr__(self) -> str:
        return f"<BufferPublisher {self.buffer!r}>"


class TwinPublisher:
    """Feeds ticks into an :class:`~src.twin.asset.Asset`.

    Ticks for wells the asset does not hold are skipped rather than raised on
    when ``strict`` is False: a replay of the whole field into a twin built
    for three wells is a reasonable thing to want, and should not die on the
    fourth well's first tick.
    """

    def __init__(self, asset, *, strict: bool = False) -> None:
        self.asset = asset
        self.strict = strict
        self.n_applied = 0
        self.n_skipped = 0

    def publish(self, tick: Tick) -> None:
        if not self.strict and tick.entity_id not in self.asset:
            self.n_skipped += 1
            return
        self.asset.update(tick.as_record())
        self.n_applied += 1

    def close(self) -> None:
        return None

    def __repr__(self) -> str:
        return (
            f"<TwinPublisher applied={self.n_applied} skipped={self.n_skipped}>"
        )


class CompositePublisher:
    """Sends each tick to several publishers, in order."""

    def __init__(self, publishers: Iterable[TickPublisher] = ()) -> None:
        self.publishers = list(publishers)

    def add(self, publisher: TickPublisher) -> TickPublisher:
        self.publishers.append(publisher)
        return publisher

    def publish(self, tick: Tick) -> None:
        for publisher in self.publishers:
            publisher.publish(tick)

    def close(self) -> None:
        for publisher in self.publishers:
            publisher.close()

    def __repr__(self) -> str:
        return f"<CompositePublisher {len(self.publishers)} destinations>"
