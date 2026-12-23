"""Invented process descriptions with a KNOWN answer. They use the six activity names so
that the same engine can run them. They say nothing about any hospital.

Population: 50 patients with lactate at 20 and antibiotics at 100 minutes (late), 30 with
antibiotics at 30 and lactate at 60. Half of the first group has Severe = true.
"""
import copy
from src.phase2_diagnosis import pipeline
from src.phase3_des import process
from tests.fixtures import earlier
from tests.fixtures.patients import patient

R, T, S, L, F, A = "ER Registration", "ER Triage", "ER Sepsis Triage", "LacticAcid", "IV Liquid", "IV Antibiotics"
NAME = process.ACT_OF


def people(late=70, early=30, abx=100):
    return ([patient(f"w{i}", f"R0 T5 S10 L20 A{abx}", i, Severe=i % 2 == 0) for i in range(late)] +
            [patient(f"e{i}", "R0 T5 S10 A30 L60", 500 + i, Severe=True) for i in range(early)])


def evidence(ps, free=((L, A), (A, L)), optional=((L, A),)):
    """free: (x, y) for which the model also allows y before x. Written by hand."""
    acts = [R, T, S, L, A]
    h = {a: {p.cid: p.first(process.CODE[a]) for p in ps if p.first(process.CODE[a]) is not None} for a in acts}
    pairs = {}
    for x in acts:
        for y in acts:
            if x != y:
                b = [c for c in h[x] if c in h[y]]
                pairs[f"{x}|{y}"] = {"both": len(b), "x_first": sum(h[x][c] < h[y][c] for c in b), "y_first": sum(h[x][c] > h[y][c] for c in b),
                                     "same_time": sum(h[x][c] == h[y][c] for c in b), "direct_step": None,
                                     "net": {"x_first": True, "y_first": (x, y) in free, "y_without_x": (x, y) in optional}}
    return {"cases": [p.cid for p in ps], "activities": acts, "hours": h, "pairs": pairs, "net_checksum": "synthetic",
            "flags": {"Severe": {p.cid: p.attrs["Severe"] for p in ps}}}


def config(wait="S", scenario="SPEC", governed=(A,), routing=("Severe",), preferred=None, rules=((S, A), (T, A)), assumption=None, conditions=None):
    arcs = [{"before": R, "after": T, "grade": "S"}, {"before": T, "after": S, "grade": "S"}, {"before": S, "after": L, "grade": "S"},
            {"before": T, "after": A, "grade": "R"}, {"before": S, "after": A, "grade": "R"}]
    for a in arcs:
        a["scenario"] = sorted({"SPEC", scenario})
    if wait:
        arcs.append({"before": L, "after": A, "grade": wait, "scenario": [scenario]})
    goals = pipeline.load_config()["goals"]
    rel = [] if preferred is None else [{"id": "X1", "type": "PREFERRED_PRECEDENCE", "about": [L, A], "maps_directly": preferred}]
    return copy.deepcopy({
        "benchmark": {"provisions": [{"id": f"gov_{a}", "activity": a} for a in governed], "declared_assumptions": {"pop": "population not recorded"},
                      "deviation_definitions": [{"id": "DEV", "benchmark": "b", "guideline_records": ["X0"], "activity": A, "kind": "interval", "origin": R,
                                                 "target_hours": 1.0, "population": "all patients of the description", "assumption": assumption, "evidence_grade": "by construction", "limitations": "synthetic"}]},
        "rules": {"rules": [{"id": f"rule_{b}_{a}", "type": "precedence", "before": b, "after": [a]} for b, a in rules], "relationships": rel,
                  "established_routing_attributes": list(routing)},
        "dependencies": {"arcs": arcs}, "goals": goals, "conditions": conditions or earlier.register()})


def run(ps=None, ev=None, **k):
    ps = ps or people()
    return pipeline.run(ev or evidence(ps), config(**k), approved=("*",))


def by_heuristic(art):
    return {c["generated_by_heuristic"]: c for c in art["candidates"] if c["transformation_parameters"]["first"] == L}


# The execution structure of the description: the wait exists by construction.
process.add_structure("SPEC", process.arcs("S1"))
