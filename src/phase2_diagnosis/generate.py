"""Stage 2. Proposals from Phase I evidence and the published heuristics.

Every ordered pair of activities and every recorded yes/no attribute is examined with the
same rules. The module contains no candidate, no activity name and no scenario. Only
OBSERVED and INFERRED claims can trigger a proposal. When a check stops a proposal and when it
is only a note is decided in config/redesign_conditions.yaml (see conditions.py).
"""
from __future__ import annotations

from . import conditions as K

HEURISTICS = {
    "resequencing": {"section": "4.3.1", "operator": "resequence", "needs": ("LATE", "SEQ", "FREE"),
                     "why": "a recorded order does not show which dependencies are necessary; a task may move to a better place"},
    "parallelism": {"section": "4.3.3", "operator": "release_dependency", "needs": ("LATE", "SEQ", "FREE"),
                    "why": "tasks are often ordered without a hard restriction that requires it; consider whether they may run in parallel"},
    "triage": {"section": "4.2.4", "operator": "release_dependency", "needs": ("LATE", "SEQ", "FREE", "LANES"),
               "why": "a general task may be split into alternatives that fit the characteristics of the cases"},
    "task_elimination": {"section": "4.2.2", "operator": "remove_activity", "needs": ("LATE", "SEQ", "OPTIONAL"),
                         "why": "a task that adds no value may be removed"},
}
SOURCE = "Reijers and Limam Mansar, Omega 33 (2005) 283-306"


def candidate_id(heuristic, first, target, attribute=None):
    return f"{heuristic}[{first} -> {target}" + (f" | {attribute}=true]" if attribute else "]")


def patterns(ev, x, y, late: set, reg: dict) -> dict:
    """Pattern checks for one ordered pair. `late`: patients with a deviation of y.
    `ok`: the number in the register is reached. `exists`: at least one patient shows it."""
    small, usual = reg["numbers"]["small_group"], reg["numbers"]["usual_share"]
    p = ev["pairs"][f"{x}|{y}"]
    hx, hy = ev["hours"][x], ev["hours"][y]
    if sum(c in hy and hx[c] < hy[c] for c in hx) != p["x_first"]:
        raise ValueError(f"{x}|{y}: recorded order and patient list disagree")
    seq = {c for c in hx if c in hy and K.in_sequence(reg, hx[c], hy[c])}
    share = len(seq) / p["both"] if p["both"] else 0.0
    return {"SEQ": {"ok": p["both"] >= small and share > usual, "exists": bool(seq), "value": f"{len(seq)} of {p['both']}"},
            "FREE": {"ok": p["net"]["y_first"], "exists": True, "value": f"net allows {y} before {x}: {p['net']['y_first']}; recorded {p['y_first']} times"},
            "OPTIONAL": {"ok": p["net"]["y_without_x"], "exists": True, "value": f"net allows {y} without {x}: {p['net']['y_without_x']}"},
            "LATE": {"ok": len(seq & late) >= small, "exists": bool(seq & late), "value": f"{len(seq & late)} of the {len(seq)} have the deviation"}}, seq


def generate(ev: dict, deviations: list, reg: dict):
    """Returns (proposals, trace). The trace holds every check, passed or failed."""
    proposals, trace = [], []
    timed = {}
    for d in deviations:
        if d["kind"] == "interval":
            timed.setdefault(d["activity"], []).append(d)
        else:
            trace.append({"deviation": d["deviation_id"], "heuristic": None, "generated": False,
                          "reason": "an occurrence deviation matches no heuristic in the catalogue subset"})
    for y in sorted(timed):
        for x in sorted(ev["activities"]):
            if x == y:
                continue
            hit = []
            for d in timed[y]:
                pt, seq = patterns(ev, x, y, set(d["patients"]), reg)
                hit.append((d, pt))
            use = [d for d, pt in hit if not K.stops(reg, "LATE", pt["LATE"])]
            pt = dict(hit[0][1], LATE={"ok": any(q["LATE"]["ok"] for _, q in hit), "exists": any(q["LATE"]["exists"] for _, q in hit), "value": "; ".join(f"{d['deviation_id']}: {q['LATE']['value']}" for d, q in hit)})
            for h, spec in HEURISTICS.items():
                attrs = sorted(ev["flags"]) if "LANES" in spec["needs"] else [None]
                for a in attrs:
                    checks = {k: pt[k] for k in spec["needs"] if k != "LANES"}
                    members = seq
                    if a is not None:
                        yes = {c for c in seq if ev["flags"][a].get(c) is True}
                        no = {c for c in seq if ev["flags"][a].get(c) is False}
                        checks["LANES"] = {"ok": min(len(yes), len(no)) >= reg["numbers"]["small_group"], "exists": bool(yes), "value": f"true {len(yes)}, false {len(no)}, missing {len(seq) - len(yes) - len(no)}"}
                        members = yes
                    failed = [k for k in spec["needs"] if K.stops(reg, k, checks[k])]
                    cid = candidate_id(h, x, y, a)
                    trace.append({"candidate_id": cid, "heuristic": h, "first": x, "target": y, "attribute": a,
                                  "checks": checks, "generated": not failed, "failed": failed})
                    if not failed:
                        proposals.append(propose(ev, h, x, y, a, checks, members, use or [d for d, _ in hit], reg))
    return proposals, trace


def states(ev, x, y, attribute, late: set, reg) -> dict:
    """Condition 15, one state per patient with both records. Only the first state can gain
    from a change of this order."""
    hx, hy = ev["hours"][x], ev["hours"][y]
    out = {"in_sequence_late": 0, "in_sequence_on_time": 0, "together_late": 0, "together_on_time": 0, "other_order": 0}
    for c in hx:
        if c not in hy or (attribute and ev["flags"][attribute].get(c) is not True):
            continue
        s = "together" if K.together(reg, hx[c], hy[c]) else "in_sequence" if hx[c] < hy[c] else None
        out["other_order" if s is None else f"{s}_{'late' if c in late else 'on_time'}"] += 1
    return out


def propose(ev, h, x, y, attribute, checks, members, devs, reg, origin="generated"):
    spec, p, gap = HEURISTICS[h], ev["pairs"][f"{x}|{y}"], reg["numbers"]["together_minutes"]
    notes = [k for k in spec["needs"] if k in checks and not checks[k]["ok"]] if origin == "generated" else []
    both = {c for c in ev["hours"][x] if c in ev["hours"][y]}
    if not set(members) <= both:
        raise ValueError("Structural Reach: the numerator is not part of the denominator")
    late = {d["deviation_id"]: len(set(members) & set(d["patients"])) for d in devs}
    st = {d["deviation_id"]: states(ev, x, y, attribute, set(d["patients"]), reg) for d in devs}
    claims = [{"kind": "OBSERVED", "text": f"{d['numerator']} of {d['denominator']}: {d['definition']}", "source": d["deviation_id"]} for d in devs]
    claims.append({"kind": "OBSERVED", "text": f"{x} is recorded strictly before {y} in {p['x_first']} of {p['both']} patients with both; the reverse in {p['y_first']}; same time in {p['same_time']}", "source": "log given to Phase I"})
    if gap:
        together = sum(c in ev["hours"][y] and K.together(reg, t, ev["hours"][y][c]) for c, t in ev["hours"][x].items())
        claims.append({"kind": "OBSERVED", "text": f"recorded within {gap:g} minutes of each other in {together} of {p['both']}; these patients already work in parallel and are left unchanged", "source": "ALREADY_TOGETHER"})
    if p["direct_step"]:
        e = p["direct_step"]
        claims.append({"kind": "OBSERVED", "text": f"direct step {x} to {y}: n = {e['n']}, mean {e['mean_h']} h, median {e['median_h']} h", "source": "Phase I performance view"})
    if "FREE" in spec["needs"]:
        claims.append({"kind": "OBSERVED", "text": checks["FREE"]["value"], "source": "Phase I net"})
        if checks["FREE"]["ok"]:
            claims.append({"kind": "INFERRED", "text": f"the order {x} then {y} is not mandatory in the discovered process", "source": "FREE"})
    if "OPTIONAL" in spec["needs"]:
        claims.append({"kind": "OBSERVED", "text": checks["OPTIONAL"]["value"], "source": "Phase I net"})
        if checks["OPTIONAL"]["ok"]:
            claims.append({"kind": "INFERRED", "text": f"{y} does not need {x} in the discovered process", "source": "OPTIONAL"})
    if attribute:
        claims.append({"kind": "OBSERVED", "text": f"{attribute}: {checks['LANES']['value']}", "source": "registration event"})
    return {"candidate_id": candidate_id(h, x, y, attribute), "origin": origin, "generated_by_heuristic": h,
            "heuristic_source": f"{SOURCE}, section {spec['section']}", "heuristic_statement": spec["why"],
            "related_deviations": [d["deviation_id"] for d in devs], "benchmark_references": sorted({r for d in devs for r in d["guideline_records"]}),
            "preconditions": checks, "notes": notes, "transformation_type": spec["operator"],
            "transformation_parameters": {"first": x, "target": y, "selector": attribute and {"attribute": attribute, "equals": True},
                                          **({"min_gap_minutes": gap} if gap else {})},
            "affected_activities": sorted({x, y}) if spec["operator"] != "release_dependency" else [y], "affected_relationships": [f"{x} -> {y}"],
            "populations": {"pattern_patients": len(members), "both_recorded": len(both), "pattern_and_deviation": late, "patient_states": st,
                            "structural_reach": len(members) / len(both) if both else None,
                            "structural_reach_note": "share of recorded pairs whose order could be changed; not eligibility, benefit or expected impact"},
            "claims": claims}
