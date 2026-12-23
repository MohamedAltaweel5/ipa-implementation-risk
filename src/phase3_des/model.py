"""Execution nets: places, transitions, guards, and a soundness check.

A net is a description of *what may start when*. It holds no time. Times arise only
when `engine.execute` runs it.
"""
from __future__ import annotations
from collections import Counter, deque
from dataclasses import dataclass, field, replace
from typing import Callable, Optional


@dataclass(frozen=True)
class Transition:
    name: str                       # unique, e.g. "LacticAcid#1"
    activity: Optional[str]         # None = silent (routing or hidden event)
    inputs: tuple                   # place names consumed
    outputs: tuple                  # place names produced
    guard: Optional[Callable] = None  # guard(patient) -> bool; None = always allowed
    priority: int = 0               # smaller fires first when completion times tie


@dataclass
class Net:
    name: str
    transitions: dict = field(default_factory=dict)
    initial: Counter = field(default_factory=Counter)
    final: Counter = field(default_factory=Counter)

    def add(self, t: Transition):
        if t.name in self.transitions:
            raise ValueError(f"duplicate transition {t.name}")
        if not t.inputs:
            raise ValueError(f"transition {t.name} has no input place and could fire for ever")
        self.transitions[t.name] = t

    def places(self) -> set:
        p = set(self.initial) | set(self.final)
        for t in self.transitions.values():
            p |= set(t.inputs) | set(t.outputs)
        return p


def enabled(net: Net, marking: Counter, patient) -> list:
    out = []
    for t in net.transitions.values():
        need = Counter(t.inputs)
        if all(marking[p] >= k for p, k in need.items()):
            if t.guard is None or t.guard(patient):
                out.append(t)
    return out


class UnsoundNet(ValueError):
    pass


def check_soundness(net: Net, max_states: int = 200_000) -> None:
    """Raise UnsoundNet unless the net always can, and only properly, complete.

    Guards are ignored (every route is explored): option to complete, proper
    completion, and no dead transition, by exhaustive reachability.
    """
    key = lambda m: tuple(sorted((p, k) for p, k in m.items() if k))
    start, goal = key(net.initial), key(net.final)
    succ, seen, queue, fired = {}, {start}, deque([start]), set()
    while queue:
        s = queue.popleft()
        m = Counter(dict(s))
        succ[s] = []
        for t in net.transitions.values():
            need = Counter(t.inputs)
            if all(m[p] >= k for p, k in need.items()):
                n = m.copy()
                n.subtract(need)
                n.update(t.outputs)
                k = key(n)
                fired.add(t.name)
                succ[s].append(k)
                if k not in seen:
                    seen.add(k)
                    queue.append(k)
                    if len(seen) > max_states:
                        raise UnsoundNet(f"{net.name}: state space exceeds {max_states}; net may be unbounded")
    if goal not in seen:
        raise UnsoundNet(f"{net.name}: final marking cannot be reached")
    dead = set(net.transitions) - fired
    if dead:
        raise UnsoundNet(f"{net.name}: dead transitions {sorted(dead)}")
    g = dict(goal)
    for s in seen:
        d = dict(s)
        if s != goal and all(d.get(p, 0) >= k for p, k in g.items()):
            raise UnsoundNet(f"{net.name}: improper completion, tokens left in {s}")
    pred = {}
    for s, ks in succ.items():
        for k in ks:
            pred.setdefault(k, []).append(s)
    can, queue = {goal}, deque([goal])
    while queue:
        for s in pred.get(queue.popleft(), []):
            if s not in can:
                can.add(s)
                queue.append(s)
    if can != seen:
        raise UnsoundNet(f"{net.name}: {len(seen - can)} reachable markings cannot complete")


# --- Dependency graphs -----------------------------------------------------------
@dataclass(frozen=True)
class Node:
    """One activity instance of one patient. `activity=None` marks a hidden event."""
    name: str
    activity: Optional[str]
    parents: frozenset              # names of nodes that must complete first
    initial_time: Optional[float] = None  # set only for events that are initial conditions


def graph(nodes) -> dict:
    g = {n.name: n for n in nodes}
    for n in g.values():
        missing = set(n.parents) - set(g)
        if missing:
            raise ValueError(f"{n.name} depends on unknown {sorted(missing)}")
    return g


def set_parents(g: dict, name: str, parents) -> dict:
    out = dict(g)
    out[name] = replace(g[name], parents=frozenset(parents))
    return out


def net_from_graph(g: dict, name: str = "net") -> Net:
    """One place per dependency arc, so a node with several parents is an AND-join and
    a node with several children is an AND-split."""
    net = Net(name)
    children = {k: [] for k in g}
    for n in g.values():
        for p in n.parents:
            children[p].append(n.name)
    for n in g.values():
        ins = tuple(f"{p}->{n.name}" for p in sorted(n.parents))
        if not ins:
            ins = (f"start->{n.name}",)
            net.initial[ins[0]] += 1
        outs = tuple(f"{n.name}->{c}" for c in sorted(children[n.name]))
        if not outs:
            outs = (f"{n.name}->end",)
            net.final[outs[0]] += 1
        net.add(Transition(n.name, n.activity, ins, outs))
    return net
