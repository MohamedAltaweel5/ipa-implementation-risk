"""Phase II, stage by stage, on descriptions whose answer is known."""
import copy
import json
import pytest

from src.phase2_diagnosis import artifact, constraints as K, deviations, generate, pipeline
from src.phase3_des import phase2_input as P3
from src.phase3_des.candidates import Spec, UnsupportedOperation
from src.phase3_des.runner import Case
from tests.fixtures import descriptions as D
from tests.fixtures.descriptions import A, F, L, R, S, T
from tests.fixtures.patients import mins, patient


def codes(c, outcome):
    return [r["code"] for r in c["constraint_results"] if r["outcome"] == outcome]


# --- Stage 1 -------------------------------------------------------------------
def defs(**k):
    return dict({"id": "D", "benchmark": "b", "guideline_records": ["G"], "activity": A, "kind": "interval", "origin": R,
                 "target_hours": 1.0, "population": "p", "assumption": None, "evidence_grade": "e", "limitations": "l"}, **k)


def test_deviation_counts_by_hand():
    ps = [patient("a", "R0 A30"), patient("b", "R0 A60"), patient("c", "R0 A61"), patient("d", "R0 L5"), patient("e", "A-5 R0")]
    ev = {"cases": [p.cid for p in ps], "hours": {A: {p.cid: p.first("A") for p in ps if p.first("A") is not None}}}
    d, o = deviations.detect(ev, [defs(), defs(id="O", kind="occurrence")], {})
    # 60 minutes is met; d has no record and is not a deviation; e lies before registration.
    assert (d["numerator"], d["denominator"], d["no_record"], d["before_origin"], d["patients"]) == (1, 3, 1, 1, ["c"])
    assert (o["numerator"], o["denominator"]) == (1, 5)


@pytest.mark.parametrize("bad", [{"population": None}, {"guideline_records": []}, {"target_hours": None}, {"origin": None}, {"kind": "guess"}, {"limitations": ""}])
def test_incomplete_benchmark_definition_is_refused(bad):
    with pytest.raises(ValueError):
        deviations.validate(defs(**bad))


def test_population_assumption_must_be_stated_even_if_null():
    d = defs(); del d["assumption"]
    with pytest.raises(ValueError):
        deviations.validate(d)


# --- Stage 2 -------------------------------------------------------------------
def test_F1_to_F4_known_good_candidates_are_generated_and_accepted():
    c = D.by_heuristic(D.run())
    assert set(c) == {"parallelism", "resequencing", "task_elimination", "triage"}
    assert {x["filtering_status"] for x in c.values()} == {"ACCEPTED"}
    assert {x["status_strict"] for x in c.values()} == {"ACCEPTED"}
    assert all(x["phase3_eligibility"]["path"] == "ELIGIBLE" for x in c.values())
    assert not any(k["kind"] == "HYPOTHETICAL" for x in c.values() for k in x["claims"])


def test_proposal_traces_evidence_deviation_pattern_and_heuristic():
    c = D.by_heuristic(D.run())["parallelism"]
    assert c["related_deviations"] == ["DEV"] and "4.3.3" in c["heuristic_source"]
    assert c["preconditions"]["SEQ"]["value"] == "70 of 100"
    assert c["populations"]["pattern_and_deviation"] == {"DEV": 70} and c["populations"]["structural_reach"] == 0.7
    assert c["transformation_parameters"] == {"first": L, "target": A, "selector": None}


@pytest.mark.parametrize("change,gone", [
    ("pattern absent", {"parallelism", "resequencing", "task_elimination", "triage"}),
    ("nobody late", {"parallelism", "resequencing", "task_elimination", "triage"}),
    ("order mandatory in the net", {"parallelism", "resequencing", "triage"}),
    ("activity mandatory in the net", {"task_elimination"}),
    ("attribute does not divide the cases", {"triage"}),
    ("too few patients", {"parallelism", "resequencing", "task_elimination", "triage"})])
def test_F10_missing_pattern_means_no_proposal(change, gone):
    ps = D.people(); ev = D.evidence(ps)
    if change == "pattern absent":
        ps = D.people(late=30, early=70); ev = D.evidence(ps)
    elif change == "nobody late":
        ps = D.people(abx=50); ev = D.evidence(ps)
    elif change == "order mandatory in the net":
        ev = D.evidence(ps, free=())
    elif change == "activity mandatory in the net":
        ev = D.evidence(ps, optional=())
    elif change == "attribute does not divide the cases":
        ev["flags"]["Severe"] = {c: True for c in ev["cases"]}
    else:
        ps = D.people(late=20, early=5); ev = D.evidence(ps)
    art = D.run(ps, ev)
    assert set(D.by_heuristic(art)) == {"parallelism", "resequencing", "task_elimination", "triage"} - gone
    t = [x for x in art["generation_trace"] if x.get("first") == L and x["heuristic"] in gone]
    assert t and all(x["failed"] for x in t)                       # the reason is on record


def test_generation_is_deterministic_and_ignores_input_order():
    ps = D.people(); a = D.run(ps); b = D.run(ps[::-1], None)
    assert [c["candidate_id"] for c in a["candidates"]] == [c["candidate_id"] for c in b["candidates"]]
    assert json.dumps(D.run(ps), sort_keys=True) == json.dumps(a, sort_keys=True)


def test_structural_reach_refuses_a_numerator_outside_the_denominator():
    ps = D.people(); ev = D.evidence(ps); d = deviations.detect(ev, D.config()["benchmark"]["deviation_definitions"], {})
    with pytest.raises(ValueError):
        generate.propose(ev, "parallelism", L, A, None, {"FREE": {"ok": True, "value": ""}}, {"stranger"}, d, D.config()["conditions"])


# --- Stage 3 -------------------------------------------------------------------
def test_F5_declared_scenario_gives_conditional_and_keeps_the_condition():
    c = D.by_heuristic(D.run(wait="H"))["parallelism"]
    assert c["filtering_status"] == "CONDITIONAL" and codes(c, "ASSUMED") == ["WAIT"]
    assert c["assumptions"]["candidate"] == [f"{A} waits for {L} (assumed in SPEC)"]
    assert [k["kind"] for k in c["claims"] if "waits" in k["text"]] == ["HYPOTHETICAL"]


@pytest.mark.parametrize("wait", ["O", None])
def test_F6_unrecorded_or_merely_observed_wait_is_unknown(wait):
    c = D.by_heuristic(D.run(wait=wait))
    assert {x["filtering_status"] for x in c.values()} == {"UNKNOWN"}
    assert all("WAIT" in codes(x, "NOT_ESTABLISHED") for x in c.values())


def test_F7_scenario_plus_a_second_gap_is_unknown_not_conditional():
    c = D.by_heuristic(D.run(wait="H", routing=()))
    assert c["triage"]["filtering_status"] == "UNKNOWN" and codes(c["triage"], "NOT_ESTABLISHED") == ["SELECTION"]
    assert c["parallelism"]["filtering_status"] == "CONDITIONAL"


@pytest.mark.parametrize("direct", [True, False])
def test_F8_preferred_order_blocks_only_the_candidate_that_imposes_the_reverse(direct):
    c = D.by_heuristic(D.run(preferred=direct))
    assert c["resequencing"]["filtering_status"] == "UNKNOWN" and codes(c["resequencing"], "NOT_ESTABLISHED") == ["PREFERRED_ORDER"]
    assert c["parallelism"]["filtering_status"] == "ACCEPTED"


def test_F9_rejections_with_every_reason():
    c = D.by_heuristic(D.run(governed=(A, L), rules=((L, A), (S, A))))
    assert set(codes(c["task_elimination"], "VIOLATED")) == {"ORDER_RULE", "GOVERNED_ACTIVITY"}
    assert {x["filtering_status"] for x in c.values()} == {"REJECTED"}


def prop(op, x, y, sel=None, dev="DEV"):
    return {"transformation_type": op, "transformation_parameters": {"first": x, "target": y, "selector": sel}, "related_deviations": [dev]}


DEVS = [{"deviation_id": "DEV", "activity": A}]


@pytest.mark.parametrize("op,x", [("remove_activity", S), ("remove_activity", T), ("release_dependency", S), ("resequence", S), ("resequence", T)])
def test_unsafe_transformations_that_the_submitted_filter_allowed_are_rejected(op, x):
    c = pipeline.load_config()
    r = K.check(prop(op, x, A), DEVS, c["rules"], c["benchmark"]["provisions"], c["dependencies"])
    assert K.status(r) == "REJECTED"


def test_unknown_transformation_is_an_error_and_irrelevant_one_is_rejected():
    c = D.config()
    with pytest.raises(ValueError):
        K.check(prop("nonsense", L, A), DEVS, c["rules"], [], c["dependencies"])
    r = K.check(prop("release_dependency", L, A, dev="OTHER"), DEVS, c["rules"], [], c["dependencies"])
    assert [x["code"] for x in r if x["outcome"] == "VIOLATED"] == ["RELEVANCE"]


def test_cycle_is_found():
    c = D.config(rules=())
    r = K.check(prop("resequence", T, A), DEVS, c["rules"], [], c["dependencies"])
    assert "STRUCTURE" in [x["code"] for x in r if x["outcome"] == "VIOLATED"]      # A after S after T after A


def test_status_rule_by_hand():
    s = lambda *o: K.status([{"outcome": x} for x in o])
    assert s("SATISFIED") == "ACCEPTED" and s("SATISFIED", "ASSUMED") == "CONDITIONAL"
    assert s("ASSUMED", "NOT_ESTABLISHED") == "UNKNOWN" and s("NOT_ESTABLISHED", "ASSUMED", "VIOLATED") == "REJECTED"
    assert K.status([{"outcome": "SATISFIED"}], count_population=True) == "UNKNOWN"


def test_strict_reading_counts_the_population_assumption():
    c = D.by_heuristic(D.run(assumption="pop"))["parallelism"]
    assert (c["filtering_status"], c["status_strict"]) == ("ACCEPTED", "UNKNOWN")
    assert c["assumptions"]["benchmark"] == {"pop": "population not recorded"}


def test_F11_equivalence_levels_and_no_op():
    art = D.run(wait="H"); reg = D.config(wait="H")["dependencies"]
    lv = {tuple(sorted(x.split("[")[0] for x in e["candidates"])): e["level"] for e in K.equivalences(art["candidates"], reg)}
    assert lv[("parallelism", "resequencing")] == 2 and lv[("parallelism", "triage")] == 3 and lv[("parallelism", "task_elimination")] == 2
    e = K.effects(prop("release_dependency", L, A), D.config(wait="H", scenario="GATED")["dependencies"])
    assert e["SPEC"]["no_op"] and not e["GATED"]["no_op"] and e["GATED"]["target_changes"]


# --- Stage 4 -------------------------------------------------------------------
def test_scores_by_hand_and_only_for_eligible():
    c = D.by_heuristic(D.run())
    assert c["parallelism"]["ex_ante_scores"]["score"] == pytest.approx(0.7 * (.5 - .3 - .1 - .1), abs=1e-4)
    assert c["resequencing"]["ex_ante_scores"]["score"] == pytest.approx(0.7 * .6, abs=1e-4)
    assert sorted(x["priority"]["rank"] for x in c.values()) == [1, 2, 3, 4]
    p = D.by_heuristic(D.run(wait="H"))["resequencing"]
    assert p["ex_ante_scores"]["provisional"] and p["priority"]["rank"] is None
    for art in (D.run(wait=None), D.run(governed=(A, L), rules=((L, A),))):
        assert all(x["ex_ante_scores"] is None and x["priority"] is None for x in D.by_heuristic(art).values())


# --- Artifact and Phase III ----------------------------------------------------
def save(tmp_path, art):
    return artifact.write(art, tmp_path / "candidates.json")


def test_same_input_gives_the_same_bytes_and_config_changes_are_visible(tmp_path):
    a = save(tmp_path, D.run()).read_bytes()
    assert a == save(tmp_path, D.run()).read_bytes()
    b = D.run(routing=())
    assert json.loads(a)["versions"]["constraints"] != b["versions"]["constraints"]
    assert json.loads(a)["versions"]["scoring"] == b["versions"]["scoring"]


def test_accepted_candidates_run_end_to_end_with_hand_calculated_times(tmp_path):
    art = P3.load(save(tmp_path, D.run()))
    p = patient("w", "R0 T5 S10 L20 A100", 1, Severe=False)        # own lag after lactate: 80
    want = {"parallelism": {"A": 90, "L": 20}, "resequencing": {"A": 90, "L": 100}, "task_elimination": {"A": 90, "L": None}, "triage": {"A": 100, "L": 20}}
    seen = set()
    for s in P3.eligible_specs(art):
        h = s.candidate_id.split("[")[0]; seen.add(h)
        assert s.evaluation_class == "ELIGIBLE" and s.status == "ACCEPTED" and s.structures == ("SPEC",)
        tr, _, b = Case(p, "SPEC").run(s)
        assert mins(tr.first(A)) == want[h]["A"] and mins(tr.first(L)) == want[h]["L"] and not b["introduced"]
    assert seen == set(want)


def test_conditions_stay_visible_in_phase3(tmp_path):
    s = next(x for x in P3.eligible_specs(P3.load(save(tmp_path, D.run(wait="H", assumption="pop")))) if "parallelism" in x.candidate_id)
    assert s.status == "CONDITIONAL" and s.conditions == (f"{A} waits for {L} (assumed in SPEC)", "pop: population not recorded")


def test_F12_every_wrong_door_is_closed(tmp_path):
    with pytest.raises(P3.Phase2InputError, match="no candidates of its own"):
        P3.load(tmp_path / "absent.json")
    f = save(tmp_path, D.run(wait="H", routing=(), governed=(A, L)))
    art = P3.load(f); ids = {c["generated_by_heuristic"]: c["candidate_id"] for c in art["candidates"] if c["transformation_parameters"]["first"] == L}
    for h in ("triage", "task_elimination"):                       # UNKNOWN and REJECTED
        with pytest.raises(P3.Phase2InputError, match="refused by the eligible pipeline"):
            P3.eligible_spec(art, ids[h])
        assert P3.diagnostic_specs(art, [ids[h]])[0].evaluation_class == "DIAGNOSTIC"
    assert {s.candidate_id for s in P3.eligible_specs(art)} == {ids["parallelism"], ids["resequencing"]}
    with pytest.raises(P3.Phase2InputError, match="not a diagnostic"):
        P3.diagnostic_specs(art, [ids["parallelism"]])
    with pytest.raises(P3.Phase2InputError, match="not in the Phase II output"):
        P3.eligible_spec(art, "invented")
    with pytest.raises(P3.Phase2InputError):
        P3.diagnostic_specs(art, [])
    edited = json.loads(f.read_text()); edited["candidates"][0]["filtering_status"] = "ACCEPTED"; f.write_text(json.dumps(edited))
    with pytest.raises(P3.Phase2InputError, match="checksum"):
        P3.load(f)
    f.write_text("{")
    with pytest.raises(P3.Phase2InputError, match="JSON"):
        P3.load(f)


def test_resealed_contradiction_is_still_refused(tmp_path):
    art = D.run(wait=None); body = {k: copy.deepcopy(v) for k, v in art.items() if k not in ("content_sha256", "schema")}
    for c in body["candidates"]:
        c["filtering_status"] = "ACCEPTED"
    with pytest.raises(P3.Phase2InputError, match="contradicts"):
        P3.load(save(tmp_path, artifact.seal(body)))


def test_F13_a_changed_phase2_contract_changes_execution(tmp_path):
    p = patient("w", "R0 T5 S10 L20 A100", 1, Severe=False)
    art = D.run(); body = {k: copy.deepcopy(v) for k, v in art.items() if k not in ("content_sha256", "schema")}
    run = lambda a: mins(Case(p, "SPEC").run(next(s for s in P3.eligible_specs(P3.load(save(tmp_path, a))) if s.candidate_id.startswith("parallelism")))[0].first(A))
    before = run(art)
    for c in body["candidates"]:
        if c["generated_by_heuristic"] == "parallelism":
            c["transformation_parameters"]["selector"] = {"attribute": "Severe", "equals": True}
    assert before == 90 and run(artifact.seal(body)) == 100


def test_unsupported_operator_or_pair_fails_clearly():
    with pytest.raises(UnsupportedOperation, match="not implemented"):
        Spec("x", "x", "teleport", L, A)
    with pytest.raises(UnsupportedOperation, match="no timing policy"):
        Spec("x", "x", "release_dependency", F, A)


def test_new_candidates_are_listed_but_not_executable_without_approval(tmp_path):
    ps = D.people()
    art = pipeline.run(D.evidence(ps), D.config())                 # nothing submitted, nothing approved
    assert art["candidates"] and all(c["phase3_eligibility"]["path"] == "NONE" for c in art["candidates"])
    assert P3.eligible_specs(P3.load(save(tmp_path, art))) == []


def test_full_path_from_a_discovered_net(tmp_path):
    """Phase I functions, unchanged, on a synthetic log; then Phase II; then Phase III."""
    import pandas as pd
    from src.phase1_discovery.discover import discover_sound_net
    from src.phase1_discovery.views import bottleneck_summary
    from src.phase2_diagnosis.evidence import collect
    from src.phase3_des.process import ACT_OF
    ps = D.people()
    df = pd.DataFrame([{"case:concept:name": p.cid, "concept:name": ACT_OF[e.code], "Severe": p.attrs["Severe"] if e.code == "R" else None,
                        "time:timestamp": pd.Timestamp("2020-01-01", tz="UTC") + pd.Timedelta(hours=e.time)} for p in ps for e in p.events])
    ev = collect(df, *discover_sound_net(df), bottleneck_summary(df)["all_edges"])
    hand = D.evidence(ps)
    for k in (f"{L}|{A}", f"{A}|{L}", f"{S}|{A}"):
        assert {q: ev["pairs"][k][q] for q in ("both", "x_first", "y_first", "same_time")} == {q: hand["pairs"][k][q] for q in ("both", "x_first", "y_first", "same_time")}
    assert ev["pairs"][f"{L}|{A}"]["net"]["y_first"] and not ev["pairs"][f"{S}|{A}"]["net"]["y_first"]
    art = pipeline.run(ev, D.config(), approved=("*",))
    specs = P3.eligible_specs(P3.load(save(tmp_path, art)))
    assert {s.candidate_id.split("[")[0] for s in specs} >= {"parallelism", "resequencing"}
    s = next(s for s in specs if s.candidate_id.startswith("parallelism"))
    assert s.candidate_id == generate.candidate_id("parallelism", L, A)
    assert mins(Case(ps[0], "SPEC").run(s)[0].first(A)) == 90


def test_F14_without_the_scenario_parallelism_is_still_found_but_stays_unknown():
    with_s, without = D.run(wait="H"), D.run(wait=None)
    ids = lambda a: [c["candidate_id"] for c in a["candidates"]]
    assert ids(with_s) == ids(without)
    strip = lambda a: [{k: t.get(k) for k in ("candidate_id", "checks", "generated")} for t in a["generation_trace"]]
    assert strip(with_s) == strip(without)
    assert D.by_heuristic(without)["parallelism"]["filtering_status"] == "UNKNOWN"
