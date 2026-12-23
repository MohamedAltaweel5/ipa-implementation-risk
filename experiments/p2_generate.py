"""Phase II on the real log: evidence, deviations, proposals, constraints, priority.
Writes runs/p2_*/candidates.json. Reads no Phase III result."""
import json, subprocess
from common import ROOT, git, new_run, save
from src.phase1_discovery.discover import discover_sound_net
from src.phase1_discovery.views import bottleneck_summary
from src.phase2_diagnosis import artifact, pipeline
from src.phase2_diagnosis.evidence import collect
from src.prep.load import load_event_log
from src.prep.scope import scope_er_core


def submitted():
    """Submitted definitions, from the frozen output. For labels and separate assessment."""
    return json.loads((ROOT / "outputs/results.json").read_text())["phase2"]["generation"]["candidates"]


def build(cfg=None, approve=False):
    """approve: also hand every plain option to Phase III (author, 23 December 2026)."""
    sc = scope_er_core(load_event_log())
    ev = collect(sc, *discover_sound_net(sc), bottleneck_summary(sc)["all_edges"])
    cfg = cfg or pipeline.load_config()
    go = lambda ids: pipeline.run(ev, cfg, submitted=submitted(), approved=ids, decision_log="PHASE_II_CENTRAL_CONDITIONS_2026-12-23.md")
    art = go(())
    if approve:
        art = go(tuple(c["candidate_id"] for c in art["candidates"] if c["filtering_status"] == "CONDITIONAL"
                       and not c["transformation_parameters"]["selector"]))
    return ev, art


if __name__ == "__main__":
    d = new_run("p2_candidates", {"decision_log": "PHASE_II_CENTRAL_CONDITIONS_2026-12-23.md"})
    ev, art = build(approve=True)
    artifact.write(art, d / "candidates.json")
    save(d, "phase1_evidence.json", {"net_checksum": ev["net_checksum"], "pairs": ev["pairs"], "attributes_examined": sorted(ev["flags"])})
    print(json.dumps(art["counts"]), "\ncomparison:")
    for r in art["comparison_with_submitted"]:
        print("  ", r["label"], r["candidate_id"], "found" if r["found_by_generation"] else f"NOT found: {r['failed_patterns']}")
    for c in art["candidates"]:
        bad = [f"{r['code']}:{r['outcome']}" for r in c["constraint_results"] if r["outcome"] != "SATISFIED"]
        s = c["ex_ante_scores"]
        print(f"{c['candidate_name'][:62]:62s} {c['filtering_status']:11s} strict {c['status_strict']:9s} {c['phase3_eligibility']['path']:10s} n={c['populations']['pattern_patients']:4d} {bad} {s and s['score']}")
    print(d)
