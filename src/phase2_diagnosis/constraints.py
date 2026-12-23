"""Stage 3. Executable constraints and the status rule.

Outcome of one constraint: SATISFIED, VIOLATED, NOT_ESTABLISHED or ASSUMED (covered only
by a declared scenario). Status: any VIOLATED -> REJECTED; else any NOT_ESTABLISHED ->
UNKNOWN; else any ASSUMED -> CONDITIONAL; else ACCEPTED. Passing is not clinical approval.
"""
from __future__ import annotations

OPERATORS = ("resequence", "release_dependency", "remove_activity")
PREFERRED = "PREFERRED_PRECEDENCE"


def structures(register: dict) -> dict:
    """Declared structures: scenario -> {activity: set of predecessors}."""
    names = sorted({s for a in register["arcs"] for s in a["scenario"]})
    out = {}
    for s in names:
        g = {}
        for a in register["arcs"]:
            g.setdefault(a["before"], set()); g.setdefault(a["after"], set())
            if s in a["scenario"] and a.get("role") != "fallback":
                g[a["after"]].add(a["before"])
        out[s] = g
    return out


def apply(g: dict, op: str, x: str, y: str) -> dict:
    """The generic transformation on an activity-level structure."""
    if op not in OPERATORS:
        raise ValueError(f"unsupported transformation {op!r}")
    if x not in g or y not in g:
        raise ValueError(f"unknown activity in {x!r} -> {y!r}")
    n = {k: set(v) for k, v in g.items()}
    if op == "remove_activity":
        del n[x]
        for v in n.values():
            v.discard(x)
        return n
    n[y].discard(x)
    if op == "resequence":
        n[x] = {y}
    return n


def acyclic(g: dict) -> bool:
    left = {k: set(v) for k, v in g.items()}
    while left:
        ready = [k for k, v in left.items() if not v]
        if not ready:
            return False
        for k in ready:
            del left[k]
        for v in left.values():
            v.difference_update(ready)
    return True


def _r(code, outcome, reason, evidence=(), scenario=None):
    return {"code": code, "outcome": outcome, "reason": reason, "evidence": list(evidence), "scenario": scenario}


def link_register(register, x, y, scenarios=None) -> dict:
    """The structures in which one link is examined. With `scenarios` (condition 14) the link has
    a wait in one structure and none in the other, and no other link has an assumed wait, so
    one assumption is tested at a time. Without it the register is used as written."""
    if not scenarios or any(a["before"] == x and a["after"] == y and a["grade"] in ("S", "R") and a.get("role") != "fallback" for a in register["arcs"]):
        return register
    lo, hi = scenarios["without_wait"], scenarios["with_wait"]
    arcs = [dict(a, scenario=[lo, hi]) for a in register["arcs"]
            if a["grade"] != "H" and not (a["before"] == x and a["after"] == y and a.get("role") != "fallback")]
    return {**register, "arcs": arcs + [{"before": x, "after": y, "grade": "H", "scenario": [hi]}]}


def wait_status(register, x, y):
    """Is it established that y waits for x? Recorded order alone never is."""
    arcs = [a for a in register["arcs"] if a["before"] == x and a["after"] == y and a.get("role") != "fallback"]
    for a in arcs:
        if a["grade"] in ("S", "R"):
            return "SATISFIED", f"dependency recorded with grade {a['grade']}", None
    for a in arcs:
        if a["grade"] == "H":
            return "ASSUMED", "not known from the log; only assumed, by a declared scenario", list(a["scenario"])
    if arcs:
        return "NOT_ESTABLISHED", "recorded only as an observed regularity (grade O)", None
    return "NOT_ESTABLISHED", "no dependency on record and no scenario declared", None


def check(prop: dict, deviations: list, rules: dict, provisions: list, register: dict, scenarios=None) -> list:
    op, t = prop["transformation_type"], prop["transformation_parameters"]
    x, y, sel = t["first"], t["target"], t["selector"]
    out = []
    if op not in OPERATORS:
        raise ValueError(f"unsupported transformation {op!r}")
    register = link_register(register, x, y, scenarios)

    broken = []
    for r in rules["rules"]:
        if r["type"] != "precedence":
            raise ValueError(f"rule {r['id']}: unsupported type {r['type']!r}")
        after = r["after"] if isinstance(r["after"], list) else [r["after"]]
        if (op != "remove_activity" and r["before"] == x and y in after) or (op == "remove_activity" and r["before"] == x):
            broken.append(r["id"])
    out.append(_r("ORDER_RULE", "VIOLATED" if broken else "SATISFIED", "breaks " + ", ".join(broken) if broken else "no project order rule is affected", broken))

    if op == "remove_activity":
        gov = [p["id"] for p in provisions if p["activity"] == x]
        out.append(_r("GOVERNED_ACTIVITY", "VIOLATED" if gov else "SATISFIED", f"{x} is measured by {', '.join(gov)}" if gov else f"no benchmark provision measures {x}", gov))

    if op == "resequence":
        pref = [r for r in rules.get("relationships", []) if r["type"] == PREFERRED and r["about"] == [x, y]]
        direct = [r["id"] for r in pref if r.get("maps_directly", True)]
        maybe = [r["id"] for r in pref if not r.get("maps_directly", True)]
        if direct:
            out.append(_r("PREFERRED_ORDER", "NOT_ESTABLISHED", f"imposes the reverse of an order that a source prefers ({', '.join(direct)})", direct))
        elif maybe:
            out.append(_r("PREFERRED_ORDER", "NOT_ESTABLISHED", f"a source may prefer the recorded order, but it does not name the activity ({', '.join(maybe)}); applicability not resolved", maybe))
        else:
            out.append(_r("PREFERRED_ORDER", "SATISFIED", "no source on record prefers the recorded order"))

    o, why, sc = wait_status(register, x, y)
    out.append(_r("WAIT", o, f"{y} waits for {x}: {why}", ["config/dependencies.yaml"], sc))

    if sel:
        ok = sel["attribute"] in (rules.get("established_routing_attributes") or [])
        out.append(_r("SELECTION", "SATISFIED" if ok else "NOT_ESTABLISHED", f"{sel['attribute']} is {'an established' if ok else 'not an established'} basis for routing patients"))

    bad = []
    for s, g in structures(register).items():
        n = apply(g, op, x, y)
        if not acyclic(n) or y not in n:
            bad.append(s)
    out.append(_r("STRUCTURE", "VIOLATED" if bad else "SATISFIED", f"creates a cycle in {', '.join(bad)}" if bad else "acyclic, target reachable in every declared structure", bad))

    hit = [d["deviation_id"] for d in deviations if d["deviation_id"] in prop["related_deviations"] and d["activity"] == y]
    out.append(_r("RELEVANCE", "SATISFIED" if hit else "VIOLATED", f"acts on the activity of {', '.join(hit)}" if hit else "does not act on the activity that has the stated deviation", hit))
    return out


def status(results: list, count_population=False) -> str:
    o = [r["outcome"] for r in results]
    if "VIOLATED" in o:
        return "REJECTED"
    if "NOT_ESTABLISHED" in o or count_population:
        return "UNKNOWN"
    return "CONDITIONAL" if "ASSUMED" in o else "ACCEPTED"


def effects(prop, register, scenarios=None) -> dict:
    """What the transformation changes in each declared structure, without any time."""
    op, t = prop["transformation_type"], prop["transformation_parameters"]
    register = link_register(register, t["first"], t["target"], scenarios)
    out = {}
    for s, g in structures(register).items():
        n = apply(g, op, t["first"], t["target"])
        out[s] = {"target_changes": n.get(t["target"]) != g[t["target"]], "no_op": n == g,
                  "changed": sorted(k for k in g if n.get(k) != g[k])}
    return out


def equivalences(props, register) -> list:
    """Level 1: same structure. Level 2: same predecessors of the target. Level 3: the same
    change of the target for a subset of patients. Only pairs with the same target."""
    st, out = structures(register), []

    def view(p):
        t = p["transformation_parameters"]
        g = {s: apply(v, p["transformation_type"], t["first"], t["target"]) for s, v in st.items()}
        return g, {s: v[t["target"]] for s, v in g.items()}, (t["selector"] or {}).get("attribute")
    vs = [(p, *view(p)) for p in props]
    for i, (p, g, a, s) in enumerate(vs):
        for q, h, b, u in vs[i + 1:]:
            if p["transformation_parameters"]["target"] != q["transformation_parameters"]["target"] or \
               p["transformation_parameters"]["first"] != q["transformation_parameters"]["first"]:
                continue
            level = None
            if a == b:
                level = 3 if s != u else 1 if g == h else 2
            if level:
                out.append({"candidates": [p["candidate_id"], q["candidate_id"]], "level": level})
    return out
