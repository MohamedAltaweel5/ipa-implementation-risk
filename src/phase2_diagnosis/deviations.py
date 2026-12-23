"""Stage 1. Measured deviations from declared benchmark definitions. No candidate here."""
from __future__ import annotations

EPS = 1e-9                           # exactly on target counts as met
REQUIRED = ("id", "benchmark", "guideline_records", "activity", "kind", "population",
            "evidence_grade", "limitations")


def validate(d: dict):
    miss = [k for k in REQUIRED if not d.get(k)]
    if d.get("kind") == "interval":
        miss += [k for k in ("origin", "target_hours") if not d.get(k)]
    elif d.get("kind") != "occurrence":
        raise ValueError(f"{d.get('id')}: unknown kind {d.get('kind')!r}")
    if "assumption" not in d:        # null is allowed: the population is established
        miss.append("assumption")
    if miss:
        raise ValueError(f"{d.get('id')}: missing {miss}")


def detect(ev: dict, definitions: list, assumptions: dict) -> list:
    out = []
    for d in definitions:
        validate(d)
        h = ev["hours"].get(d["activity"], {})
        n_all = len(ev["cases"])
        if d["kind"] == "interval":
            valid = {c: v for c, v in h.items() if v >= 0}
            late = sorted(c for c, v in valid.items() if v > d["target_hours"] + EPS)
            den, missing, odd = len(valid), n_all - len(h), len(h) - len(valid)
            rule = f"first {d['activity']} more than {d['target_hours']:g} h after {d['origin']}"
        else:
            late = sorted(set(ev["cases"]) - set(h))
            den, missing, odd = n_all, 0, 0
            rule = f"no {d['activity']} recorded in the window"
        out.append({
            "deviation_id": d["id"], "benchmark_id": d["benchmark"], "guideline_records": d["guideline_records"],
            "definition": rule, "kind": d["kind"], "activity": d["activity"], "target_hours": d.get("target_hours"),
            "time_origin": d.get("origin"), "eligible_cohort": "recorded, inside the window, not before the origin" if d["kind"] == "interval" else "all cases",
            "numerator": len(late), "denominator": den, "pct": 100 * len(late) / den if den else None,
            "no_record": missing, "before_origin": odd, "guideline_population": d["population"],
            "assumption": {d["assumption"]: assumptions[d["assumption"]]} if d["assumption"] else {},
            "evidence_grade": d["evidence_grade"], "limitations": d["limitations"], "patients": late})
    return out
