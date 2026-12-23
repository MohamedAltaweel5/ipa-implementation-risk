"""The reversed order on every allowed link: what the target gains and what the first step pays.
Usage: python p3_swaps.py <candidates.json>. TP0 only, S0 and S1. The swap of lactate and
antibiotics is DIAGNOSTIC (its clinical question is open) and is labelled so."""
import sys
import numpy as np, pandas as pd
from common import load_patients, new_run
from src.phase3_des import phase2_input
from src.phase3_des.metrics import met
from src.phase3_des.process import ACT_OF, CODE
from src.phase3_des.runner import Case
from p3_links import in_cohort

if __name__ == "__main__":
    art = phase2_input.load(sys.argv[1]); P = load_patients()
    specs = [s for s in phase2_input.eligible_specs(art) if s.operator == "resequence" and not s.attribute] + phase2_input.diagnostic_specs(art, ["resequencing[LacticAcid -> IV Antibiotics]"])
    d = new_run("p3_swaps", {"artifact": sys.argv[1], "artifact_sha256": art["content_sha256"], "candidates": [vars(s) for s in specs]}); out = []
    for s in specs:
        x, y = CODE[s.first], CODE[s.target]
        for sc in ("S0", "S1"):
            rows, breaches = [], 0
            for p in P:
                c = Case.for_link(p, s, sc, "M3"); t, r, b = c.run(s); breaches += len(b["introduced"])
                g = lambda k: None if t.first(ACT_OF[k]) is None else t.first(ACT_OF[k])
                rows.append((p, r.affected, {k: (p.first(k), g(k)) for k in "SLFA"}))
            ch = [z for _, a, z in rows if a]; dx = 60 * np.array([z[x][1] - z[x][0] for z in ch])
            rec = {"candidate": s.candidate_id, "class": s.evaluation_class, "scenario": sc, "patients_changed": len(ch), "first_step": s.first,
                   "first_step_delay_median_min": float(np.median(dx)), "first_step_delay_q25": float(np.quantile(dx, .25)), "first_step_delay_q75": float(np.quantile(dx, .75)),
                   "first_step_later_by_more_than_1h": int((dx > 60).sum()), "first_step_earlier": int((dx < -1).sum()), "order_rules_newly_broken": breaches}
            for k, h in (("A", 1), ("A", 3), ("F", 3)):
                co = [z[k] for p, _, z in rows if in_cohort(p, k)]
                b, a = sum(met(u, h) for u, _ in co), sum(met(v, h) for _, v in co)
                rec.update({f"{k}_{h}h_before": b, f"{k}_{h}h_after": a, f"{k}_{h}h_pp": 100 * (a - b) / len(co)})
            out.append(rec)
    T = pd.DataFrame(out); T.to_csv(d / "results.csv", index=False)
    pd.set_option("display.width", 220); print(T.round(2).T.to_string()); print(d)
