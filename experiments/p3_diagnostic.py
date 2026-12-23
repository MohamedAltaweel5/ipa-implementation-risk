"""Phase III, DIAGNOSTIC evaluation of candidates that Phase II did not pass.
Usage: python p3_diagnostic.py <candidates.json> <candidate> [<candidate> ...]
Results show how the model behaves. They are not ranked, scored or used as a claim."""
import json, sys
from common import new_run, save
from p3_common import REPS, compare_with_stored, execute, summarise
from src.phase3_des import phase2_input

if __name__ == "__main__":
    art = phase2_input.load(sys.argv[1]); specs = phase2_input.diagnostic_specs(art, sys.argv[2:])
    d = new_run("p3_diagnostic", {"artifact": sys.argv[1], "artifact_sha256": art["content_sha256"], "replications": REPS, "candidates": [vars(s) for s in specs],
                                  "label": "DIAGNOSTIC: not eligible, not ranked, not a claim"})
    R, pts = execute(specs, "DIAGNOSTIC"); R.to_csv(d / "replications.csv", index=False); pts.to_csv(d / "patients.csv.gz", index=False)
    S = summarise(R); S.to_csv(d / "summary.csv", index=False)
    c = compare_with_stored(R); save(d, "comparison_with_stored_E3.json", c)
    print("DIAGNOSTIC"); print(S[["candidate", "filtering_status", "scenario", "policy", "att_1h_R", "structurally_changed", "lactate_recorded_primary"]].round(2).to_string(index=False))
    print(json.dumps(c)); print(d)
