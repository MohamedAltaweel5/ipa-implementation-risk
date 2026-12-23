"""Stage 4. Ex-ante priority with the submitted formula and catalogue signs.

Weights are choices of this study, not validated values. Nothing from Phase III is read.
"""
from __future__ import annotations

from .score import score_candidate

SCORED = ("ACCEPTED", "CONDITIONAL")


def prioritise(cands: list, goals: dict) -> None:
    for c in cands:
        if c["filtering_status"] not in SCORED:
            c["ex_ante_scores"], c["priority"] = None, None
            continue
        pop = c["populations"]
        base = {"candidate_id": c["candidate_id"], "heuristic": c["generated_by_heuristic"], "affected_cases": pop["pattern_patients"]}
        prof = {"base": goals["weights"], **{p["id"]: p["weights"] for p in goals.get("sensitivity_profiles", [])}}
        s = {k: score_candidate(base, w, pop["both_recorded"]) for k, w in prof.items()}
        c["ex_ante_scores"] = {"catalogue_signs": s["base"]["catalogue_effects"], "structural_reach": pop["structural_reach"],
                               "score": s["base"]["score"], "by_weight_profile": {k: v["score"] for k, v in s.items()},
                               "provisional": c["filtering_status"] == "CONDITIONAL",
                               "note": "signs are general expectations of the catalogue; weights are study choices"}
    ok = [c for c in cands if c["filtering_status"] == "ACCEPTED"]
    for i, c in enumerate(sorted(ok, key=lambda c: (-c["ex_ante_scores"]["score"], c["candidate_id"])), 1):
        c["priority"] = {"rank": i, "of": len(ok)}
    for c in cands:
        if c["filtering_status"] == "CONDITIONAL":
            c["priority"] = {"rank": None, "provisional": True, "reason": "not compared with other candidates while its condition is open"}
