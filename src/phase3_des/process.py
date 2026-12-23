"""From a recorded patient to an execution graph, under a named structure.

Structure = scenario (S0 / S1) x variant (M1 / M2); see config/dependencies.yaml.
"""
from __future__ import annotations
from collections import namedtuple
from dataclasses import dataclass
from pathlib import Path
import yaml

from .model import Node, graph

R, T, S, L, F, A = ("ER Registration", "ER Triage", "ER Sepsis Triage",
                    "LacticAcid", "IV Liquid", "IV Antibiotics")
CODE = {R: "R", T: "T", S: "S", L: "L", F: "F", A: "A"}
ACT_OF = {v: k for k, v in CODE.items()}
TX = "TX"                            # hidden treatment start (variant M2)
SCENARIOS, VARIANTS = ("S0", "S1"), ("M1", "M2", "M3")

_REG = yaml.safe_load((Path(__file__).resolve().parents[2] / "config" /
                       "dependencies.yaml").read_text())
_COND = yaml.safe_load((Path(__file__).resolve().parents[2] / "config" / "redesign_conditions.yaml").read_text())
CO_GAP_H = _COND["numbers"]["together_minutes"] / 60.0

Event = namedtuple("Event", "code occ time")   # time in hours from registration


@dataclass(frozen=True)
class Patient:
    cid: str
    events: tuple                    # Event, sorted by time then file order
    attrs: dict                      # values True / False / None (missing)
    index: int = 0                   # stable index used only for random streams

    def first(self, code):
        for e in self.events:
            if e.code == code:
                return e.time
        return None


def arcs(scenario: str) -> dict:
    """after-code -> [(before-code, grade, is_fallback)] from the register."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario}")
    out = {}
    for a in _REG["arcs"]:
        if scenario in a["scenario"]:
            out.setdefault(CODE[a["after"]], []).append(
                (CODE[a["before"]], a["grade"], a.get("role") == "fallback"))
    return out


_ARCS = {s: arcs(s) for s in SCENARIOS}
_GAP = {}                            # scenario -> smallest gap (hours) that counts as a sequence


def link_structure(scenario: str, first: str, target: str, gap_minutes: float) -> str:
    """The structure in which ONE link is examined: S1 with an assumed wait of `target` for
    `first`, S0 without it. No other link has an assumed wait. An order seen in the log
    (grade O) of the same link is not a wait and is left out of both. Returns its name."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario}")
    x, y = CODE[first], CODE[target]
    n = f"{scenario}|{x}>{y}|{gap_minutes:g}"
    if n not in _ARCS:
        own = {k: list(v) for k, v in _ARCS["S0"].items()}
        own[y] = [a for a in own.get(y, []) if a[0] != x or a[2]]
        if scenario == "S1":
            own[y].append((x, "H", False))
        _ARCS[n], _GAP[n] = own, gap_minutes / 60.0
    return n


def add_structure(scenario: str, arcs_by_after: dict):
    """Register a structure of a synthetic process description. The structures of the case
    study come only from config/dependencies.yaml and cannot be replaced."""
    if scenario in SCENARIOS:
        raise ValueError(f"{scenario} is defined in config/dependencies.yaml")
    _ARCS[scenario] = arcs_by_after


def name(code, occ=1):
    return f"{code}#{occ}"


def build(p: Patient, scenario: str, variant: str = "M1"):
    """Return (graph, recorded) where recorded maps node name -> recorded time.

    Every recorded event is represented once. Events before registration become
    initial conditions. Nothing is added that the patient did not have, except the
    hidden TX node of variant M2.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}")
    reg = _ARCS[scenario]
    t = {name(e.code, e.occ): e.time for e in p.events}
    first = {e.code: e.time for e in reversed(p.events) if e.occ == 1}
    nodes = {}
    for e in p.events:
        n = name(e.code, e.occ)
        if e.code == "R" or e.time < 0:
            nodes[n] = Node(n, ACT_OF[e.code], frozenset(), initial_time=e.time)
            continue
        if e.occ > 1:
            nodes[n] = Node(n, ACT_OF[e.code], frozenset({name(e.code, e.occ - 1)}))
            continue
        main, fallback = [], []
        for b, grade, fb in reg.get(e.code, []):
            if b not in first:
                continue
            gap = _GAP.get(scenario, 0.0)
            ok = (first[b] < e.time if not gap else e.time - first[b] > gap + 1e-9) if grade == "H" else first[b] <= e.time
            if ok:
                (fallback if fb else main).append(b)
        # Fallbacks are listed from weakest to closest; use the closest only.
        chosen = main or fallback[-1:] or ["R"]
        nodes[n] = Node(n, ACT_OF[e.code], frozenset(name(b) for b in chosen))
    a, f = name("A"), name("F")
    if variant in ("M2", "M3") and a in nodes and f in nodes and abs(t[a] - t[f]) <= CO_GAP_H \
            and f not in nodes[a].parents and a not in nodes[f].parents:
        start = min(t[a], t[f])
        na, nf = nodes[a], nodes[f]
        if na.initial_time is None and nf.initial_time is None and \
                all(t[q] <= start for q in na.parents | nf.parents if q != name("L")):
            common = {q for q in na.parents | nf.parents if t[q] <= start}
            nodes[TX] = Node(TX, None, frozenset(common))
            t[TX] = start
            nodes[a] = Node(a, na.activity, frozenset({TX} | (na.parents - common)))
            nodes[f] = Node(f, nf.activity, frozenset({TX} | (nf.parents - common)))
    s, l = name("S"), name("L")
    if variant == "M3" and s in nodes and l in nodes and nodes[s].initial_time is None and t[l] < t[s]:
        # Route seen in the log: the laboratory record comes before the triage document.
        # Grade O. It fixes an order, not a cause; candidates drop it without moving S.
        nodes[s] = Node(s, nodes[s].activity, nodes[s].parents | {l})
    return graph(nodes.values()), t


def inherited_exceptions(p: Patient) -> list:
    """Rule or structural arcs contradicted by the recorded order."""
    first = {e.code: e.time for e in reversed(p.events) if e.occ == 1}
    out = []
    for after, preds in _ARCS["S1"].items():
        for b, grade, _fb in preds:
            if grade in ("S", "R") and after in first and b in first and first[b] > first[after]:
                out.append(f"{b}>{after}")
    return out
