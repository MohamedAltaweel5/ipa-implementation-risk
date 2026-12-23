"""Run patients through the baseline or a candidate net in counterfactual mode.

Every activity keeps the patient's own recorded lag unless its predecessors changed
(assumption A1). Only the lag of antibiotics after a removed lactate gate comes from a
timing policy.
"""
from __future__ import annotations

from . import candidates as C
from .clinical import runtime_breaches
from .engine import execute
from .model import check_soundness, net_from_graph
from .process import CODE, TX, build, link_structure, name
from .timing import new_abx_lag, new_lag, recorded_lags, replay_source, ungated_start

_A, _L, _S = name("A"), name("L"), name("S")
_checked = set()


def _shape(g):
    return tuple(sorted((n, tuple(sorted(x.parents))) for n, x in g.items()))


def sound(net, g):
    """Exhaustive soundness check, once per distinct structure."""
    k = _shape(g)
    if k not in _checked:
        check_soundness(net)
        _checked.add(k)


class Case:
    """One patient under one structure, with nets built once and reused. A candidate is a
    Spec delivered by Phase II; None is the baseline."""

    def __init__(self, p, scenario, variant="M1", bundled=False):
        self.p, self.scenario, self.variant, self.bundled = p, scenario, variant, bundled
        self.g, self.t = build(p, scenario, variant)
        self.own = recorded_lags(self.g, self.t)
        self._nets = {}
        self.waits = True            # False: this structure says that the examined wait does not exist

    @classmethod
    def for_link(cls, p, spec, scenario, variant="M1"):
        """The patient in the structure where only the link of this candidate is examined."""
        c = cls(p, link_structure(scenario, spec.first, spec.target, spec.min_gap_minutes), variant)
        c.waits = scenario == "S1"
        return c

    def plan(self, cand):
        if cand not in self._nets:
            # No wait, nothing to release. The order may still hold for another reason, for
            # instance fluids started together with antibiotics, and that is not touched.
            on = self.waits or (cand is not None and cand.operator != "release_dependency")
            r = C.transform(cand if on else None, self.g, self.p, self.bundled)
            net = net_from_graph(r.graph, f"{cand.candidate_id if cand else 'baseline'}/{self.scenario}/{self.variant}")
            sound(net, r.graph)
            self._nets[cand] = (r, net)
        return self._nets[cand]

    def run(self, cand=None, policy="TP0", pool=None, replication=0, theta=None, overhead=0.0):
        r, net = self.plan(cand)
        over = {}
        generic = cand is not None and cand.min_gap_minutes > 0
        if r.regated and generic:
            x, y = CODE[cand.first], CODE[cand.target]
            start = max(self.t[q] for q in r.graph[name(y)].parents)
            if self.waits:
                over[name(y)] = new_lag(policy, self.p, x, y, start, pool, replication, overhead)
            else:                        # swapped without a wait: the target keeps its time
                over[name(y)] = (self.t[name(y)] - start, "held")
        elif r.regated:
            lag, label = new_abx_lag(policy, self.p, pool, replication, theta, overhead)
            if TX in r.graph[_A].parents:    # bundled: the shared start moves
                over[TX] = (max(lag - self.own[_A], 0.0), label)
            else:
                over[_A] = (lag, label)
        first = name(CODE[cand.first]) if generic else _L
        if first in r.changed and cand.operator == "resequence":   # moved: own lag after the new predecessor
            over[first] = (self.own[first], "own")
        for n in (_S, TX, _L):       # an order-only arc dropped, event itself not redesigned
            if n in r.changed and n not in over:
                over[n] = (self.t[n] - max(self.t[q] for q in r.graph[n].parents), "held")
        tr = execute(net, self.p.cid, replay_source(self.t, self.own, over))
        return tr, r, runtime_breaches(self.p, tr)
