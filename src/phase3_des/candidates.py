"""Generic structural operators on the execution graph.

This package defines no candidate. What to change, in whom and under which conditions
comes from the Phase II artifact (see phase2_input.py). An operator changes only which
activities exist and what each one waits for. It has no access to a clock.
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from typing import Optional

from .process import ACT_OF, CODE, TX, name
from .timing import in_sequence, is_lactate_first

_A, _L, _S = name("A"), name("L"), name("S")
TARGETS = (ACT_OF["A"], ACT_OF["F"])          # activities with a published time target


class UnsupportedOperation(ValueError):
    pass


@dataclass(frozen=True)
class Spec:
    """One candidate as delivered by Phase II. None stands for the baseline."""
    candidate_id: str
    candidate_name: str
    operator: str
    first: str
    target: str
    attribute: Optional[str] = None
    status: str = ""
    evaluation_class: str = ""       # ELIGIBLE or DIAGNOSTIC
    conditions: tuple = ()
    structures: tuple = ()
    artifact_sha256: str = ""
    min_gap_minutes: float = 0.0     # from Phase II; 0 is the earlier reading (any earlier record)

    def __post_init__(self):
        if self.operator not in OPERATORS:
            raise UnsupportedOperation(f"{self.candidate_id}: operator {self.operator!r} is not implemented")
        if self.target not in TARGETS or self.first == self.target or self.first not in CODE or CODE[self.first] in ("R", "T"):
            raise UnsupportedOperation(f"{self.candidate_id}: no timing policy for {self.first} -> {self.target}")
        if not self.min_gap_minutes and (self.first, self.target) != (ACT_OF["L"], ACT_OF["A"]):
            raise UnsupportedOperation(f"{self.candidate_id}: no timing policy for {self.first} -> {self.target} without the smallest gap from Phase II")


@dataclass(frozen=True)
class Result:
    graph: dict
    affected: bool                   # eligible and changed in structure
    regated: bool                    # the target lost its assumed or established wait
    changed: tuple                   # nodes whose predecessor set changed
    removed: tuple = ()


def _gate(g, y=_A) -> set:
    """Direct predecessors of the target, looking through the hidden start."""
    pa = set(g[y].parents)
    return pa | set(g[TX].parents) if TX in pa else pa


def release_dependency(g: dict, bundled: bool = False, x: str = _L, y: str = _A) -> dict:
    """The target no longer waits for the first activity, directly or through TX."""
    if x not in _gate(g, y):
        return dict(g)               # no such wait in this structure: nothing to release
    out = dict(g)
    a = g[y]
    pa = set(a.parents)
    if TX in g and TX in pa:
        if bundled and x in g[TX].parents:       # both treatments move together
            out[TX] = replace(g[TX], parents=g[TX].parents - {x})
        else:                        # the target leaves the shared start; the other stays
            pa = (pa - {TX}) | set(g[TX].parents)
    out[y] = replace(a, parents=frozenset(pa - {x} or {name("R")}))
    return out


def _detach(g: dict, x: str = _L) -> dict:
    """The first activity moves or disappears. The examined wait concerns the target only, so
    steps that merely follow it in the record do not follow it now; the runner holds them at
    their recorded time. For lactate these are sepsis triage (order-only arc, M3) and the
    shared treatment start; for sepsis triage it is lactate. Antibiotics DO follow sepsis
    triage when it moves, because a rule requires that order."""
    out = dict(g)
    for n in {_L: (_S, TX), _S: (_L,)}.get(x, ()):
        if n in out and x in out[n].parents:
            out[n] = replace(out[n], parents=out[n].parents - {x} or frozenset({name("R")}))
    return out


def resequence(g: dict, bundled: bool = False, x: str = _L, y: str = _A) -> dict:
    """Release, and the first activity now follows the target."""
    out = _detach(release_dependency(g, bundled, x, y), x)
    if g[x].initial_time is None:
        out[x] = replace(out[x], parents=frozenset({y}))
    return out


def remove_activity(g: dict, bundled: bool = False, x: str = _L, y: str = _A) -> dict:
    """Release, and every occurrence of the first activity disappears."""
    if (x, y) != (_L, _A):
        raise UnsupportedOperation(f"{x} -> {y}: removal is rejected by Phase II for every other pair and is not implemented")
    gone = {n for n in g if n.startswith("L#")}
    out = {n: replace(x, parents=x.parents - gone) for n, x in _detach(release_dependency(g, bundled)).items() if n not in gone}
    for n, x in out.items():
        if not x.parents and x.initial_time is None:
            raise ValueError(f"{n} lost every predecessor")
    return out


OPERATORS = {"release_dependency": release_dependency, "resequence": resequence, "remove_activity": remove_activity}


def eligible(p, spec: Optional[Spec]) -> bool:
    """The pattern recorded in this patient, inside the window, and the selector if any.
    A missing attribute is not true."""
    if spec is None:
        return False
    gap = getattr(spec, "min_gap_minutes", 0)
    if gap:
        x, y = CODE[spec.first], CODE[spec.target]
        ok = in_sequence(p, x, y, gap) and p.first(y) >= 0 and (y != "A" or p.first("S") is not None)
    else:                            # the earlier reading, defined for lactate and antibiotics
        ok = is_lactate_first(p) and p.first("S") is not None and p.first("A") >= 0
    return ok and (spec.attribute is None or p.attrs.get(spec.attribute) is True)


def transform(spec: Optional[Spec], g: dict, p, bundled: bool = False) -> Result:
    if not eligible(p, spec):
        return Result(g, False, False, ())
    x, y = name(CODE[spec.first]), name(CODE[spec.target])
    new = OPERATORS[spec.operator](g, bundled, x, y)
    if getattr(spec, "min_gap_minutes", 0) and new[y].parents != g[y].parents:
        # registration_first: triage may be recorded before arrival, treatment may not start then
        new[y] = replace(new[y], parents=new[y].parents | {name("R")})
    removed = tuple(n for n in g if n not in new)
    changed = tuple(n for n in new if new[n].parents != g[n].parents)
    return Result(new, bool(changed or removed), x in _gate(g, y) and x not in _gate(new, y), changed, removed)
