"""The central register of redesign conditions, on cases worked out by hand."""
import copy
import re
from pathlib import Path
import pytest

from src.phase2_diagnosis import conditions as Q, pipeline
from src.phase3_des import phase2_input as P3
from src.phase3_des.candidates import Spec, UnsupportedOperation
from src.phase3_des.runner import Case
from tests.fixtures import descriptions as D
from tests.fixtures.descriptions import A, F, L, R, S, T
from tests.fixtures.patients import mins, patient

ROOT = Path(__file__).resolve().parents[2]
REG = Q.load()


def spec(x, y, gap=5.0):
    return Spec(f"t[{x}>{y}]", "t", "release_dependency", x, y, min_gap_minutes=gap)


def run(p, x, y, sc, **k):
    t, r, _ = Case.for_link(p, spec(x, y), sc, "M3").run(spec(x, y), **k)
    return {a: mins(t.first(a)) for a in (S, L, F, A)}, r


# --- The register --------------------------------------------------------------
def test_sixteen_conditions_each_with_a_question_a_role_and_a_basis():
    assert sorted(c["nr"] for c in REG["conditions"]) == list(range(1, 17))
    assert all(c["question"].endswith("?") or c["role"] == "patient" for c in REG["conditions"])


def test_every_check_in_the_code_is_in_the_register():
    code = "".join((ROOT / f"src/phase2_diagnosis/{f}.py").read_text() for f in ("constraints", "generate"))
    used = set(re.findall(r'_r\("([A-Z_]+)"', code)) | {"LATE", "SEQ", "FREE", "OPTIONAL", "LANES"}
    assert used <= {c["id"] for c in REG["conditions"]}


@pytest.mark.parametrize("bad", [{"role": "maybe"}, {"gate": "OTHER"}, {"basis": None}, {"number": "invented"}])
def test_incomplete_register_is_refused(bad):
    r = copy.deepcopy(REG); r["conditions"][0].update(bad)
    with pytest.raises(ValueError):
        Q.validate(r)


# --- Numbers inform, they do not decide ----------------------------------------
def test_one_late_patient_is_shown_and_marked_not_hidden():
    ps = D.people(late=1, early=5)
    c = D.by_heuristic(D.run(ps, conditions=REG))["parallelism"]
    assert set(c["notes"]) == {"LATE", "SEQ"} and c["filtering_status"] == "ACCEPTED"


def test_an_order_never_seen_before_is_shown_and_the_rules_decide():
    ps = D.people(); ev = D.evidence(ps, free=(), optional=())
    c = D.by_heuristic(D.run(ps, ev, conditions=REG, governed=(A, L)))
    assert c["parallelism"]["notes"] == ["FREE"] and c["parallelism"]["filtering_status"] == "ACCEPTED"
    assert c["task_elimination"]["filtering_status"] == "REJECTED"
    art = D.run(ps, ev, conditions=REG)
    ruled = [x for x in art["candidates"] if x["transformation_parameters"]["first"] in (S, T)]
    assert ruled and {x["filtering_status"] for x in ruled} == {"REJECTED"}
    assert all(x["phase3_eligibility"]["path"] == "DIAGNOSTIC" for x in ruled)          # visible, never eligible


# --- Already done together -----------------------------------------------------
def test_five_minutes_apart_is_together_and_a_little_more_is_a_sequence():
    assert not Q.in_sequence(REG, 1.0, 1.0 + 5 / 60) and Q.together(REG, 1.0, 1.0 + 5 / 60)
    assert Q.in_sequence(REG, 1.0, 1.0 + 5.1 / 60) and not Q.together(REG, 1.0, 1.0 + 5.1 / 60)


def test_patient_states_by_hand():
    ps = ([patient("a", "R0 T5 S10 L20 A100", 1, Severe=True)] + [patient("b", "R0 T5 S10 L20 A40", 2, Severe=True)] +
          [patient("c", "R0 T5 S10 L98 A100", 3, Severe=True)] + [patient("d", "R0 T5 S10 L20 A23", 4, Severe=True)] + [patient("e", "R0 T5 S10 A30 L60", 5, Severe=True)])
    c = D.by_heuristic(D.run(ps, conditions=REG))["parallelism"]
    assert c["populations"]["patient_states"]["DEV"] == {"in_sequence_late": 1, "in_sequence_on_time": 1, "together_late": 1, "together_on_time": 1, "other_order": 1}
    assert c["populations"]["pattern_patients"] == 2 and c["transformation_parameters"]["min_gap_minutes"] == 5


# --- Every unknown wait is examined the same way ---------------------------------
@pytest.mark.parametrize("wait", ["H", "O", None])
def test_an_unknown_wait_is_examined_with_and_without_it(wait):
    c = D.by_heuristic(D.run(wait=wait, conditions=REG))["parallelism"]
    assert c["filtering_status"] == "CONDITIONAL" and c["structures_to_run"] == ["S0", "S1"]
    assert c["effect_by_structure"]["S0"]["no_op"] and c["effect_by_structure"]["S1"]["target_changes"]


def test_an_established_wait_is_not_turned_into_an_assumption():
    assert D.by_heuristic(D.run(wait="S", conditions=REG))["parallelism"]["filtering_status"] == "ACCEPTED"


def test_what_the_log_cannot_show_is_stated_where_it_matters():
    c = D.by_heuristic(D.run(conditions=REG))
    assert [n["activity"] for n in c["parallelism"]["cannot_check"]] == ["blood cultures"]


# --- The engine, one link at a time ----------------------------------------------
P = patient("p", "R0 T5 S10 L20 F60 A100", 7)


@pytest.mark.parametrize("x,y,want", [
    (L, A, {S: 10, L: 20, F: 60, A: 90}),        # 10 + (100 - 20)
    (F, A, {S: 10, L: 20, F: 60, A: 50}),        # 10 + (100 - 60)
    (L, F, {S: 10, L: 20, F: 50, A: 100}),       # 10 + (60 - 20)
    (S, F, {S: 10, L: 20, F: 55, A: 100})])      # 5 + (60 - 10)
def test_released_times_by_hand(x, y, want):
    assert run(P, x, y, "S1")[0] == want
    assert run(P, x, y, "S0")[0] == {S: 10, L: 20, F: 60, A: 100}


def test_fluids_after_antibiotics_by_hand():
    q = patient("q", "R0 T5 S10 L20 A60 F100", 8)
    assert run(q, A, F, "S1")[0][F] == 50 and run(q, A, F, "S0")[0][F] == 100


@pytest.mark.parametrize("events", ["R0 T5 S10 L20 F100 A100", "R0 T5 S10 L20 F96 A100", "R0 T5 S10 L20 A98 F100"])
def test_a_patient_treated_with_both_together_is_left_alone(events):
    q = patient("q", events, 9)
    for x, y in ((F, A), (A, F)):
        for sc in ("S0", "S1"):
            t, r = run(q, x, y, sc)
            assert not r.affected and t[A] == mins(q.first("A")) and t[F] == mins(q.first("F"))


def test_without_the_wait_nothing_moves_even_when_treatments_start_together():
    q = patient("q", "R0 T5 S10 L20 F100 A102", 9)
    for x, y in ((L, A), (L, F), (S, F)):
        t, r = run(q, x, y, "S0")
        assert not r.affected and (t[F], t[A]) == (100, 102)


def test_added_delay_is_added():
    assert run(P, L, A, "S1", overhead=7 / 60)[0][A] == 97


def test_a_new_link_needs_the_limit_from_phase2():
    with pytest.raises(UnsupportedOperation, match="smallest gap"):
        Spec("x", "x", "release_dependency", F, A)
    with pytest.raises(UnsupportedOperation, match="no timing policy"):
        Spec("x", "x", "release_dependency", T, A, min_gap_minutes=5)


def test_the_limit_travels_in_the_artifact(tmp_path):
    from src.phase2_diagnosis import artifact
    a = P3.load(artifact.write(D.run(wait="H", conditions=REG, rules=((R, A), (S, A), (T, A))), tmp_path / "c.json"))
    assert {s.min_gap_minutes for s in P3.eligible_specs(a)} == {5}


# --- The reversed order: the target gains the same, the first step pays --------------
def swap(p, x, y, sc):
    s = Spec(f"t[{x}<{y}]", "t", "resequence", x, y, min_gap_minutes=5)
    t, r, b = Case.for_link(p, s, sc, "M3").run(s)
    return {a: mins(t.first(a)) for a in (S, L, F, A)}, b


@pytest.mark.parametrize("x,y,want", [
    (L, A, {S: 10, L: 100, F: 60, A: 90}),       # A = 10 + 80; L = 90 + own 10
    (F, A, {S: 10, L: 20, F: 100, A: 50}),       # A = 10 + 40; F = 50 + own 50
    (L, F, {S: 10, L: 60, F: 50, A: 100}),       # F = 10 + 40; L = 50 + own 10
    (S, F, {S: 60, L: 20, F: 55, A: 150})])      # F = 5 + 50; S = 55 + own 5; A must follow S: 60 + own 90
def test_swapped_times_by_hand(x, y, want):
    got, b = swap(P, x, y, "S1")
    assert got == want and not b["introduced"]


def test_a_swap_without_a_wait_only_delays_the_first_step():
    assert swap(P, L, A, "S0")[0] == {S: 10, L: 110, F: 60, A: 100}
    assert swap(P, F, A, "S0")[0] == {S: 10, L: 20, F: 150, A: 100}
    q = patient("q", "R0 T5 S10 L20 F100 A102", 9)       # treatments start together, fluids then triage
    t, b = swap(q, S, F, "S0")
    assert t[F] == 100 and t[S] == 105 and t[A] >= t[S] and not b["introduced"]


def test_treatment_never_starts_before_registration():
    q = patient("q", "T-195 R0 S2 F28 A28 L29", 9)
    assert run(q, S, F, "S1")[0][F] == 26               # registration 0 + own 26, not -195 + 26
    t, b = swap(q, S, F, "S1")
    assert t[F] >= 0 and not b["introduced"]
