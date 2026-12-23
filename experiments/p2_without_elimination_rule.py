"""What Phase II would offer without condition 7 (no step that the benchmark asks for is removed).
Information only: the rule stays (author, 23 December 2026). Nothing here enters Phase III."""
import copy, json
from common import new_run, save
from p2_generate import build, submitted
from src.phase2_diagnosis import pipeline

if __name__ == "__main__":
    d = new_run("p2_without_elimination_rule", {"changed": "provisions emptied for the GOVERNED_ACTIVITY check only; everything else as configured"})
    plain = lambda a: {c["candidate_id"]: c["filtering_status"] for c in a["candidates"] if not c["transformation_parameters"]["selector"]}
    ev, art = build(); cfg = copy.deepcopy(pipeline.load_config()); cfg["benchmark"]["provisions"] = []
    a, b = plain(art), plain(pipeline.run(ev, cfg, submitted=submitted()))
    count = lambda z: {s: sum(v == s for v in z.values()) for s in ("ACCEPTED", "CONDITIONAL", "UNKNOWN", "REJECTED")}
    out = {"with_rule": count(a), "without_rule": count(b), "changed": {k: [a[k], b[k]] for k in a if a[k] != b[k]}}
    save(d, "result.json", out); print(json.dumps(out, indent=1)); print(d)
