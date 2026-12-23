"""Gate B: each candidate does what its contract says. Times in minutes, by hand."""
import pytest

from src.phase3_des.metrics import row, summarise, wni, wni_components
from src.phase3_des.process import build
from src.phase3_des.runner import Case
from src.phase3_des.timing import DonorPool, PoolTooSmall, stream
from tests.fixtures.patients import donors, mins, patient
from tests.fixtures.specs import LABELS, SPECS

# S at 10, lactate 20, antibiotics 50: own lag after the gate = 30.
P = patient("P", "R0 T5 S10 L20 A50", 1)
# With a repeated lactate and a fluid.
REP = patient("REP", "R0 T5 S10 L20 F40 A50 L90", 2)
LBS = patient("LBS", "R0 T5 L7 S10 A50", 3)          # lactate before sepsis triage
AF = patient("AF", "R0 T5 S10 A30 L40", 4)           # antibiotics first
NOA = patient("NOA", "R0 T5 S10 L20", 5)             # no recorded antibiotics
TIE = patient("TIE", "R0 T5 S10 L30 A30", 6)         # same timestamp: no order observed


def run(p, cand, sc="S1", pol="TP0", **k):
    tr, r, b = Case(p, sc, k.pop("variant", "M1"), k.pop("bundled", False)).run(SPECS[cand], pol, **k)
    return {e.name: mins(e.event_time) for e in tr.events}, r, b


@pytest.mark.parametrize("p", [P, REP, LBS, AF, NOA, TIE])
@pytest.mark.parametrize("sc", ["S0", "S1"])
@pytest.mark.parametrize("v", ["M1", "M2", "M3"])
def test_baseline_replays_the_recorded_times(p, sc, v):
    t, r, b = run(p, "N0", sc, variant=v)
    assert {k: x for k, x in t.items() if k != "TX"} == {f"{e.code}#{e.occ}": mins(e.time) for e in p.events}
    assert not r.affected and not b["introduced"]


def test_gate_exists_only_in_S1():
    assert "L#1" in build(P, "S1")[0]["A#1"].parents
    assert "L#1" not in build(P, "S0")[0]["A#1"].parents
    for p in (AF, TIE):
        assert "L#1" not in build(p, "S1")[0]["A#1"].parents


def test_C1_S1_TP0_by_hand():
    t, r, _ = run(P, "C1")
    assert t == {"R#1": 0, "T#1": 5, "S#1": 10, "A#1": 40, "L#1": 50}   # L: own lag 10 after A
    assert r.affected and r.regated


def test_C1_S0_changes_lactate_only():
    t, r, _ = run(P, "C1", "S0")
    assert t == {"R#1": 0, "T#1": 5, "S#1": 10, "A#1": 50, "L#1": 60} and not r.regated


def test_C2_S1_by_hand_and_S0_is_a_no_op():
    t, r, _ = run(P, "C2")
    assert t == {"R#1": 0, "T#1": 5, "S#1": 10, "L#1": 20, "A#1": 40}
    t0, r0, _ = run(P, "C2", "S0")
    assert not r0.affected and t0["A#1"] == 50 and t0["L#1"] == 20


def test_C2_lactate_and_antibiotics_are_pending_together():
    tr, _, _ = Case(P, "S1").run(SPECS["C2"])
    e = {x.name: x for x in tr.events}
    overlap = min(e["A#1"].event_time, e["L#1"].event_time) - max(e["A#1"].enabled_at, e["L#1"].enabled_at)
    assert mins(overlap) == 10


def test_C1_and_C2_share_antibiotic_time_and_differ_in_lactate_time():
    a, b = run(P, "C1")[0], run(P, "C2")[0]
    assert a["A#1"] == b["A#1"] and a["L#1"] != b["L#1"]


def test_C3_needs_a_true_flag_and_missing_is_not_true():
    for flag, eligible in ((True, True), (False, False), (None, False)):
        q = patient("Q", "R0 T5 S10 L20 A50", 1, InfectionSuspected=flag)
        t, r, _ = run(q, "C3")
        assert r.affected is eligible and t["A#1"] == (40 if eligible else 50)


def test_C4_removes_every_lactate_and_rewires():
    t, r, _ = run(REP, "C4")
    assert r.removed == ("L#1", "L#2") and not any(k.startswith("L") for k in t)
    assert t["A#1"] == 40 and t["F#1"] == 40                       # fluid unchanged
    t0, r0, _ = run(REP, "C4", "S0")
    assert t0["A#1"] == 50 and r0.affected and not r0.regated       # S0: only lactate is lost


def test_repeated_lactate_follows_the_moved_first_one():
    t, _, _ = run(REP, "C1")
    assert t["A#1"] == 40 and t["L#1"] == 50 and t["L#2"] == 120     # own gap of 70 kept


def test_lactate_before_triage_gives_no_TP0_gain_and_never_puts_A_before_S():
    for c in LABELS:
        t, _, b = run(LBS, c)
        assert t["A#1"] == 50 and not b["introduced"]
    pool = DonorPool(donors(40, 0) + [P])
    for c in LABELS:
        t, _, b = run(LBS, c, pol="TP1", pool=pool)
        assert t["A#1"] >= t["S#1"] and not b["introduced"]


def test_order_only_arc_is_dropped_without_moving_sepsis_triage():
    assert "L#1" in build(LBS, "S0", "M3")[0]["S#1"].parents
    for sc in ("S0", "S1"):
        for c in LABELS:
            t, _, b = run(LBS, c, sc, variant="M3")
            assert t["S#1"] == 10 and t["A#1"] == 50 and not b["introduced"]


@pytest.mark.parametrize("p", [AF, NOA, TIE])
@pytest.mark.parametrize("c", LABELS)
def test_ineligible_patients_are_identical_to_baseline(p, c):
    for pol in ("TP0", "TP1", "TP2"):
        t, r, _ = run(p, c, pol=pol, pool=DonorPool(donors() + [P]))
        assert not r.affected and t == run(p, "N0")[0]


def test_no_cap_donor_lag_can_make_antibiotics_later():
    t, _, _ = run(P, "C2", pol="TP1", pool=DonorPool(donors(40, 200)))
    assert t["A#1"] == 210 > 50


def test_overhead_can_turn_a_gain_into_a_loss():
    assert run(P, "C2", overhead=5 / 60)[0]["A#1"] == 45
    assert run(P, "C2", overhead=30 / 60)[0]["A#1"] == 70


def test_TP2_keeps_the_patients_rank():
    don = [patient(f"D{i}", f"R0 T5 S10 A{10 + i} L90", 100 + i) for i in range(1, 41)]
    gated = [patient(f"G{i}", f"R0 T5 S10 L20 A{20 + 10 * i}", 200 + i) for i in range(1, 10)]
    pool = DonorPool(don + gated)
    out = [run(g, "C2", pol="TP2", pool=pool)[0]["A#1"] for g in gated]
    assert out == sorted(out) and len(set(out)) == 9
    assert out[4] == pytest.approx(10 + 20.5)                       # 5th of 9: median of 1..40


def test_TP3_by_hand():
    assert run(P, "C2", pol="TP3", theta=0)[0]["A#1"] == 50
    assert run(P, "C2", pol="TP3", theta=0.5)[0]["A#1"] == 30
    assert run(P, "C2", pol="TP3", theta=1)[0]["A#1"] == 10


def test_small_pool_stops_instead_of_falling_back():
    with pytest.raises(PoolTooSmall):
        DonorPool(donors(29))


def test_a_patient_is_never_their_own_donor():
    me = patient("ME", "R0 T5 L7 S10 A99", 7)            # is gated and is also a donor
    pool = DonorPool(donors(30, 10) + [me])
    assert "ME" in pool.by_id
    draws = {round(pool.draw(stream(r, 7, "A#1"), "ME") * 60, 6) for r in range(300)}
    assert draws == {10.0}


def test_hidden_start_moves_antibiotics_alone_or_bundled():
    q = patient("B", "R0 T5 S10 L20 F49 A50", 8)         # fluid and antibiotics co-recorded
    assert "TX" in build(q, "S1", "M2")[0]
    alone = run(q, "C2", variant="M2")[0]
    both = run(q, "C2", variant="M2", bundled=True)[0]
    assert (alone["A#1"], alone["F#1"]) == (40, 49)
    assert (both["A#1"], both["F#1"]) == (40, 39)


CO = patient("CO", "R0 T5 S10 L20 F49 A50 L90", 31)      # shared start, after lactate
MID = patient("MID", "R0 T5 S10 F48 L49 A50", 32)        # lactate between fluid and antibiotics
LBC = patient("LBC", "R0 T5 L7 S10 F49 A50", 33)         # lactate before sepsis triage


@pytest.mark.parametrize("p", [P, REP, LBS, CO, MID, LBC])
@pytest.mark.parametrize("v", ["M1", "M2", "M3"])
@pytest.mark.parametrize("pol", ["TP0", "TP1", "TP2", "TP3"])
def test_C1_C2_C3_C4_give_one_antibiotic_time_and_leave_the_rest_alone(p, v, pol):
    """Regression: C4 once lost the policy lag in patients with a shared start."""
    pool = DonorPool(donors(40, 12) + [P, REP])
    rec = {f"{e.code}#{e.occ}": mins(e.time) for e in p.events}
    g = max(rec["S#1"], rec["L#1"])
    if pol == "TP0":
        want = 10 + rec["A#1"] - g
    elif pol == "TP3":
        want = 10 + 0.4 * (rec["A#1"] - 10)
    else:
        want = 22
    for c in LABELS:
        t, _, b = run(p, c, "S1", pol, variant=v, pool=pool, replication=1, theta=0.6)
        assert t["A#1"] == pytest.approx(want), c
        for n in ("T#1", "S#1", "F#1"):
            assert n not in rec or t[n] == rec[n], (c, n)
        if c in ("C2", "C3"):
            assert t["L#1"] == rec["L#1"]
        assert not b["introduced"]


@pytest.mark.parametrize("p", [P, REP, LBS, CO, MID, LBC])
@pytest.mark.parametrize("v", ["M1", "M2", "M3"])
@pytest.mark.parametrize("bundled", [False, True])
def test_under_S0_no_candidate_moves_anything_but_lactate(p, v, bundled):
    pool = DonorPool(donors(40, 12) + [P, REP])
    rec = {f"{e.code}#{e.occ}": mins(e.time) for e in p.events}
    for c in LABELS:
        for pol in ("TP0", "TP1", "TP2"):
            t, r, _ = run(p, c, "S0", pol, variant=v, pool=pool, bundled=bundled)
            assert not r.regated
            for n in ("T#1", "S#1", "F#1", "A#1"):
                assert n not in rec or t[n] == rec[n], (c, n)


def test_order_rules_flag_inherited_and_introduced_breaches():
    inh = patient("I", "R0 F2 T5 S10 L20 A50", 9)
    _, _, b = run(inh, "C2")
    assert b["inherited"] == [("triage_before_treatment", "T", "F")] and b["introduced"] == []
    from src.phase3_des.clinical import breaches
    assert breaches({"S": 2, "A": 1}) == {("screening_before_antibiotics", "S", "A")}
    assert breaches({"S": 1, "A": 1}) == set()
    assert breaches({"A": 1}) == set()                    # unrecorded S: not assessed


def test_streams_do_not_depend_on_candidate_patients_or_order():
    pool = DonorPool(donors(40, 10) + [patient(f"E{i}", f"R0 T5 S10 A{20 + i} L90", 500 + i) for i in range(40)])
    ps = [patient(f"X{i}", "R0 T5 S10 L20 A50", i) for i in range(20)]
    go = lambda seq, c: {p.cid: run(p, c, pol="TP1", pool=pool, replication=3)[0]["A#1"] for p in seq}
    assert go(ps, "C1") == go(ps[::-1], "C2") == {**go(ps[:7], "C4"), **go(ps[7:], "C4")}
    assert len(set(go(ps, "C1").values())) > 5


def cohort_rows(cand="N0"):
    rows = []
    for p in [P, REP, LBS, AF, NOA, TIE, patient("LATE", "R0 T5 S10 L20 F200 A100", 10),
              patient("EXACT", "R0 T5 S10 A60", 11), patient("EARLY", "A-5 R0 T5 S10", 12)]:
        rows.append(row(p, Case(p, "S1").run(SPECS[cand])[0]))
    return rows


def test_metrics_by_hand():
    s = summarise(cohort_rows())
    # Primary: P50 REP50 LBS50 AF30 TIE30 LATE100 EXACT60. NOA and EARLY are not scored.
    assert (s["att_1h_R"]["num"], s["att_1h_R"]["den"]) == (6, 7)    # 60 min exactly is met
    assert (s["att_3h_R"]["num"], s["att_3h_R"]["den"]) == (7, 7)
    assert (s["att_1h_S"]["num"], s["att_1h_S"]["den"]) == (6, 7)    # LATE: 90 min
    assert (s["fluid_3h_R"]["num"], s["fluid_3h_R"]["den"]) == (1, 2)
    assert (s["lactate_recorded"]["num"], s["lactate_recorded"]["den"]) == (7, 9)
    assert mins(s["tta_r"]["median"]) == 50


def test_wni_by_hand_and_elimination_shows_the_loss():
    c = wni_components(cohort_rows())                               # REP and LATE have both
    assert c["n"] == 2 and c["missed"] == {"antibiotics_1h": 1, "fluids_3h": 1, "lactate_recorded": 0, "screening": 0}
    assert wni(c) == pytest.approx(0.75)
    d = wni_components(cohort_rows("C4"))
    assert d["missed"]["lactate_recorded"] == 2


def test_subgroups_weighted_by_size_equal_the_aggregate():
    rows = cohort_rows("C2")
    a = [r for r in rows if r["case"] in ("P", "REP", "LBS", "LATE")]
    b = [r for r in rows if r not in a]
    s, x, y = (summarise(z)["att_1h_R"] for z in (rows, a, b))
    assert s["num"] == x["num"] + y["num"] and s["den"] == x["den"] + y["den"]
