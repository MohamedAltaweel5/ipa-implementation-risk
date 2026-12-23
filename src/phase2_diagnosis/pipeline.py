"""Stages 1 to 4 in order. Input: Phase I evidence and configuration. Output: the artifact."""
from __future__ import annotations
from pathlib import Path
import yaml

from ..prep.constants import CONFIG_DIR
from . import artifact, conditions as Q, constraints as K
from .deviations import detect
from .generate import HEURISTICS, candidate_id, generate, patterns, propose
from .heuristics import CATALOGUE
from .prioritise import prioritise

VERSION = "3.0"


def load_config(d: Path = CONFIG_DIR) -> dict:
    r = lambda f: yaml.safe_load((Path(d) / f).read_text())
    return {"benchmark": r("ssc_benchmark.yaml"), "rules": r("clinical_rules.yaml"),
            "dependencies": r("dependencies.yaml"), "goals": r("goals.yaml"),
            "conditions": Q.load(d)}


def versions(ev, cfg) -> dict:
    return {"phase1_net": ev["net_checksum"], "benchmark": artifact.digest([cfg["benchmark"][k] for k in ("deviation_definitions", "declared_assumptions", "provisions")]),
            "heuristics": artifact.digest([HEURISTICS, CATALOGUE]), "conditions": artifact.digest(cfg["conditions"]),
            "constraints": artifact.digest([cfg["rules"].get(k) for k in ("rules", "relationships", "established_routing_attributes")]),
            "dependencies": artifact.digest(cfg["dependencies"]), "scoring": artifact.digest(cfg["goals"]), "phase2": VERSION}


def content_key(transform: dict):
    """Submitted definition -> (heuristic, first, target, attribute). Used only for labels."""
    k = transform["type"]
    if k == "reorder":
        return "resequencing", transform["before"], transform["move"], None
    if k == "parallelize":
        return "parallelism", transform["activities"][0], transform["activities"][1], None
    if k == "eliminate":
        return "task_elimination", transform["activity"], None, None
    if k == "triage_split":
        return "triage", None, None, transform["attribute"]
    raise ValueError(k)


def submitted_key(c, ref):
    """Elimination and triage name one element only; the rest is their stated deviation and
    the pair of the submitted parallelism candidate."""
    h, x, y, a = content_key(c["transform"])
    return h, x or ref[0], y or ref[1], a


def run(ev: dict, cfg: dict, submitted=(), approved=(), decision_log="none") -> dict:
    """submitted: submitted definitions, used for labels and separate assessment only.
    approved: IDs of new candidates that the author allows to be executed ('*' = all)."""
    b, rules, reg, cond = cfg["benchmark"], cfg["rules"], cfg["dependencies"], Q.validate(cfg["conditions"])
    scen = cond["wait_scenarios"] if cond["wait_scenarios"]["apply_to_every_link"] else None
    devs = detect(ev, b["deviation_definitions"], b["declared_assumptions"])
    props, trace = generate(ev, devs, cond)
    found = {p["candidate_id"]: p for p in props}

    ref = next((content_key(c["transform"])[1:3] for c in submitted if c["transform"]["type"] == "parallelize"), (None, None))
    comparison, labels = [], {}
    for c in submitted:
        h, x, y, a = submitted_key(c, ref)
        cid = candidate_id(h, x, y, a)
        labels[cid] = c["candidate_id"].split("_")[0]
        row = {"label": labels[cid], "submitted_id": c["candidate_id"], "candidate_id": cid, "found_by_generation": cid in found}
        if cid not in found:
            t = next(t for t in trace if t.get("candidate_id") == cid)
            row["failed_patterns"] = {k: t["checks"][k]["value"] for k in t["failed"]}
            timed = [d for d in devs if d["kind"] == "interval" and d["activity"] == y]
            _, seq = patterns(ev, x, y, set(), cond)
            mem = {q for q in seq if a is None or ev["flags"][a].get(q) is True}
            props.append(propose(ev, h, x, y, a, t["checks"], mem, timed, cond, origin="submitted_definition"))
        comparison.append(row)

    v = versions(ev, cfg)
    out = []
    for p in props:
        res = K.check(p, devs, rules, b["provisions"], reg, scen)
        st = K.status(res)
        eff = K.effects(p, reg, scen)
        pop_as = {k: t for d in devs if d["deviation_id"] in p["related_deviations"] for k, t in d["assumption"].items()}
        strict = K.status(res, count_population=bool(pop_as))
        sc = sorted({s for r in res if r["outcome"] == "ASSUMED" for s in r["scenario"]})
        claims = list(p["claims"])
        for r in res:
            if r["outcome"] == "ASSUMED":
                claims.append({"kind": "HYPOTHETICAL", "text": f"{r['reason']} ({', '.join(sc)})", "source": "config/dependencies.yaml"})
            if r["outcome"] == "NOT_ESTABLISHED":
                claims.append({"kind": "HYPOTHETICAL", "text": f"not established: {r['reason']}", "source": r["code"]})
        claims += [{"kind": "HYPOTHETICAL", "text": t, "source": k} for k, t in pop_as.items()]
        label = labels.get(p["candidate_id"])
        allowed = label is not None or "*" in approved or p["candidate_id"] in approved
        if not allowed:
            elig = {"path": "NONE", "reason": "new candidate; execution needs the author's approval"}
        elif st in ("ACCEPTED", "CONDITIONAL") and p["origin"] == "generated":
            elig = {"path": "ELIGIBLE", "reason": st}
        else:
            elig = {"path": "DIAGNOSTIC", "reason": st if p["origin"] == "generated" else f"not generated from the evidence; {st}"}
        t = p["transformation_parameters"]
        act = [s for s, e in eff.items() if e["target_changes"]]
        p.update({
            "candidate_name": label or p["candidate_id"], "candidate_version": VERSION, "claims": claims,
            "cannot_check": Q.not_in_log(cond, [t["target"]] if act else []),
            "applicability": {"patients": p["populations"]["pattern_patients"], "rule": f"{t['first']} recorded " + (f"more than {t['min_gap_minutes']:g} min before" if t.get("min_gap_minutes") else "strictly before") + f" {t['target']}" + (f" and {t['selector']['attribute']} is true" if t["selector"] else "")},
            "constraint_results": res, "filtering_status": st, "status_strict": strict,
            "expected_mechanism": (f"{t['target']} may start earlier in structure {', '.join(act)}; no effect on it in {', '.join(s for s in eff if s not in act) or 'none'}" if act else f"no effect on {t['target']} in any declared structure"),
            "effect_by_structure": eff, "structures_to_run": sorted(eff),
            "assumptions": {"candidate": sc and [f"{t['target']} waits for {t['first']} (assumed in {', '.join(sc)})"] or [], "benchmark": pop_as},
            "evidence_references": sorted({e for r in res for e in r["evidence"]} | set(p["benchmark_references"])),
            "phase3_eligibility": elig, "configuration_version": artifact.digest(v)})
        out.append(p)
    prioritise(out, cfg["goals"])
    out.sort(key=lambda c: c["candidate_id"])
    slim = [{k: x for k, x in d.items() if k != "patients"} for d in devs]
    return artifact.seal({"versions": v, "decision_log_version": decision_log, "deviations": slim, "conditions": cond["conditions"], "numbers": cond["numbers"], "candidates": out,
                          "comparison_with_submitted": comparison, "equivalences": K.equivalences([c for c in out if c["candidate_name"] != c["candidate_id"]], reg),
                          "generation_trace": trace,
                          "counts": {"checks": len(trace), "generated": len(found), "by_status": {s: sum(c["filtering_status"] == s for c in out if c["origin"] == "generated") for s in ("ACCEPTED", "CONDITIONAL", "UNKNOWN", "REJECTED")}}})
