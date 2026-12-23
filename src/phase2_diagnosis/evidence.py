"""What Phase I hands to Phase II: possible orders in the discovered net, recorded orders
in the scoped log, and the performance view. Phase I code is called, not changed.

This module states facts. It names no heuristic and no candidate.
"""
from __future__ import annotations
import hashlib
import json
from collections import deque

from ..prep.constants import ACT, CASE, ER_CORE_ACTIVITIES, REFERENCE_ACTIVITY, TS


def net_checksum(net) -> str:
    """Checksum of the structure. PNML files get new random identifiers in every run."""
    lab = lambda t: t.label or "tau"
    sig = sorted((sorted(lab(a.source) for a in p.in_arcs), sorted(lab(a.target) for a in p.out_arcs))
                 for p in net.places)
    return hashlib.sha256(json.dumps(sig).encode()).hexdigest()


def net_relation(net, im, fm, x, y) -> dict:
    """Over all complete runs of the net: can x come first, can y, can y occur without x?"""
    from pm4py.objects.petri_net.semantics import enabled_transitions, execute
    out = {"x_first": False, "y_first": False, "y_without_x": False}
    todo, seen = deque([(im, "")]), set()
    while todo:
        m, o = todo.popleft()
        k = (frozenset((p.name, c) for p, c in m.items()), o)
        if k in seen:
            continue
        seen.add(k)
        if m == fm:
            out["x_first"] |= o == "xy"
            out["y_first"] |= o == "yx"
            out["y_without_x"] |= o == "y"
        for t in enabled_transitions(net, m):
            c = "x" if t.label == x else "y" if t.label == y else ""
            todo.append((execute(t, net, m), o + c if c and c not in o else o))
    return out


def _flag(v):
    s = str(v).strip().lower()
    return True if s == "true" else False if s == "false" else None


def collect(scoped, net, im, fm, edges) -> dict:
    """scoped: the log given to Phase I. edges: Phase I performance view (all edges)."""
    acts = [a for a in ER_CORE_ACTIVITIES if (scoped[ACT] == a).any()]
    first = scoped.groupby([CASE, ACT])[TS].min().unstack().reindex(columns=ER_CORE_ACTIVITIES)
    reg = scoped[scoped[ACT] == REFERENCE_ACTIVITY].drop_duplicates(CASE).set_index(CASE)
    flags = {}
    for c in reg.columns:
        v = reg[c].map(_flag)
        if v.notna().any() and reg[c].dropna().map(_flag).notna().all():
            flags[c] = {k: (None if x is None or x != x else bool(x)) for k, x in v.items()}
    direct = {(e["from"], e["to"]): e for e in edges}
    pairs = {}
    for x in acts:
        for y in acts:
            if x == y:
                continue
            both = first[first[x].notna() & first[y].notna()]
            e = direct.get((x, y))
            pairs[f"{x}|{y}"] = {
                "both": len(both), "x_first": int((both[x] < both[y]).sum()), "y_first": int((both[x] > both[y]).sum()),
                "same_time": int((both[x] == both[y]).sum()), "net": net_relation(net, im, fm, x, y),
                "direct_step": e and {"n": e["frequency"], "mean_h": e["mean_delay_h"], "median_h": e["median_delay_h"]}}
    hours = {a: {c: (t - first.at[c, REFERENCE_ACTIVITY]).total_seconds() / 3600
                 for c, t in first[a].dropna().items()} for a in acts}
    return {"cases": sorted(first.index), "activities": acts, "hours": hours, "flags": flags,
            "pairs": pairs, "net_checksum": net_checksum(net)}
