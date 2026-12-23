"""The event-driven engine: clock, event calendar, marking, joins, deadlock detection.

Convention:  completion time = enabling time + lag.
The log has one timestamp per activity, so a lag mixes waiting, processing and
documentation delay. It is never called a processing duration.
"""
from __future__ import annotations
import heapq
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Optional

from .model import Net, enabled


class DeadlockError(RuntimeError):
    pass


class EngineError(RuntimeError):
    pass


class Calendar:
    """Priority queue ordered by (time, priority, sequence). `sequence` is the order of
    scheduling, so ties always resolve the same way."""

    def __init__(self):
        self._heap, self._seq, self._cancelled = [], 0, set()

    def push(self, time: float, priority: int, event) -> int:
        self._seq += 1
        heapq.heappush(self._heap, (time, priority, self._seq, event))
        return self._seq

    def cancel(self, event_id: int):
        self._cancelled.add(event_id)

    def pop(self):
        while self._heap:
            time, priority, seq, event = heapq.heappop(self._heap)
            if seq not in self._cancelled:
                return time, seq, event
        return None

    def pending(self) -> list:
        return [(t, e) for t, _p, s, e in sorted(self._heap, key=lambda x: x[:3])
                if s not in self._cancelled]

    def __len__(self):
        return sum(1 for x in self._heap if x[2] not in self._cancelled)


@dataclass
class Executed:
    name: str
    activity: Optional[str]
    enabled_at: float
    lag: float
    event_time: float               # simulated event time, not a proven completion time
    lag_source: str
    after: tuple                    # transitions that produced the consumed tokens


@dataclass
class Trace:
    patient: object
    net: str
    events: list = field(default_factory=list)

    def time(self, name: str) -> Optional[float]:
        for e in self.events:
            if e.name == name:
                return e.event_time
        return None

    def first(self, activity: str) -> Optional[float]:
        for e in self.events:
            if e.activity == activity:
                return e.event_time
        return None

    def count(self, activity: str) -> int:
        return sum(e.activity == activity for e in self.events)

    def visible(self) -> list:
        return [e for e in self.events if e.activity is not None]


def execute(net: Net, patient, lag_source: Callable, start: float = -math.inf,
            monitors=(), max_events: int = 100_000) -> Trace:
    """Run one patient through one net.

    lag_source(patient, transition, clock) -> (lag, label). A lag must be finite and
    non-negative. A transition whose inputs are all initial tokens may instead be given
    an absolute time by returning (time, "initial"): that is how events recorded before
    the start of the clock enter, as initial conditions.
    Each monitor is called as monitor(trace, marking, clock) after every event.
    """
    marking = Counter(net.initial)
    owner = {}                      # place -> transition that last produced its token
    initial_places = set(net.initial)
    cal, trace = Calendar(), Trace(patient, net.name)
    clock = start
    n_done = 0

    def schedule():
        progress = True
        while progress:
            progress = False
            for t in enabled(net, marking, patient):
                need = Counter(t.inputs)
                # An earlier transition in this pass may have taken a shared token.
                if any(marking[p] < k for p, k in need.items()):
                    continue
                marking.subtract(need)       # reserve the tokens while the event is pending
                value, label = lag_source(patient, t, clock)
                if label == "initial":
                    if not set(t.inputs) <= initial_places:
                        raise EngineError(f"{t.name}: only an initial event may have a fixed time")
                    when, at, lag = value, value, 0.0
                else:
                    if not math.isfinite(value) or value < 0:
                        raise EngineError(f"{t.name}: invalid lag {value!r} for patient {patient!r}")
                    at, lag = clock, value
                    when = clock + value
                after = tuple(sorted({owner[p] for p in t.inputs if p in owner}))
                cal.push(when, t.priority, (t, at, lag, label, after))
                progress = True

    schedule()
    while True:
        item = cal.pop()
        if item is None:
            break
        when, _seq, (t, at, lag, label, after) = item
        if when < clock:
            raise EngineError(f"clock would move back from {clock} to {when} at {t.name}")
        clock = when
        marking.update(t.outputs)
        for p in t.outputs:
            owner[p] = t.name
        trace.events.append(Executed(t.name, t.activity, at, lag, clock, label, after))
        for m in monitors:
            m(trace, marking, clock)
        n_done += 1
        if n_done > max_events:
            raise EngineError(f"more than {max_events} events for patient {patient!r}")
        schedule()

    left = +marking
    if left != +Counter(net.final):
        raise DeadlockError(
            f"patient={patient!r} net={net.name} time={clock} marking={dict(left)} "
            f"expected={dict(net.final)} pending={cal.pending()} "
            f"done={[e.name for e in trace.events]}")
    return trace
