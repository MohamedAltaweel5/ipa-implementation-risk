"""Phase III, eligible candidates only, as delivered by Phase II.
Usage: python p3_eligible.py <candidates.json>"""
import json, sys
import pandas as pd
from common import load_patients, new_run, save
from p3_common import REPS, compare_with_stored, execute, summarise
from src.phase3_des import phase2_input
from src.phase3_des.stats import Arrays, bootstrap, percentile

if __name__ == "__main__":
    art = phase2_input.load(sys.argv[1]); specs = phase2_input.eligible_specs(art)
    d = new_run("p3_eligible", {"artifact": sys.argv[1], "artifact_sha256": art["content_sha256"], "versions": art["versions"], "replications": REPS,
                                "candidates": [vars(s) for s in specs]})
    if not specs:
        save(d, "note.json", {"result": "Phase II delivered no eligible candidate"}); raise SystemExit("no eligible candidate")
    R, pts = execute(specs, "ELIGIBLE"); R.to_csv(d / "replications.csv", index=False); pts.to_csv(d / "patients.csv.gz", index=False)
    S = summarise(R); S.to_csv(d / "summary.csv", index=False)
    q = {f"{s.candidate_name}|{p}|{h}h|{o}": (s, p, h, o) for s in specs for p in REPS for h in (1, 3) for o in "RS"}
    pt, D = bootstrap(Arrays(load_patients()), q, 2000)
    pd.DataFrame([{"evaluation_class": "ELIGIBLE", "contrast": k + " vs baseline, structure with the wait", "difference": pt[k], "lo": percentile(D[k])[0], "hi": percentile(D[k])[1]} for k in q]).to_csv(d / "paired_differences.csv", index=False)
    c = compare_with_stored(R); save(d, "comparison_with_stored_E3.json", c)
    save(d, "ranking.json", {"ranking": None, "reason": f"{len(specs)} eligible candidate(s), status {sorted({s.status for s in specs})}; conditional candidates are not ranked"})
    print(S[["candidate", "filtering_status", "scenario", "policy", "att_1h_R", "d_att_1h_R", "att_3h_R", "structurally_changed", "antibiotics_before_lactate_among_changed", "wni_change_pct"]].round(2).to_string(index=False))
    print(json.dumps(c)); print(d)
