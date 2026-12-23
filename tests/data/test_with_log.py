"""Checks that need the event log. Skipped when it is absent."""
import json
from pathlib import Path

from tests.fixtures.specs import LABELS, SPECS

ROOT = Path(__file__).resolve().parents[2]


def test_log_and_cohort_counts(cohort):
    assert len(cohort) == 1050 and sum(len(p.events) for p in cohort) == 5542
    assert sum(p.first("A") is not None for p in cohort) == 811


def test_replay_reproduces_every_recorded_time(cohort):
    from src.phase3_des.runner import Case
    for sc in ("S0", "S1"):
        for v in ("M1", "M2", "M3"):
            for p in cohort:
                c = Case(p, sc, v); tr, _, b = c.run()
                assert len(tr.visible()) == len(p.events) and not b["introduced"]
                assert all(abs(e.event_time - c.t[e.name]) * 3600 < 1 for e in tr.visible())


def test_no_candidate_introduces_an_order_breach(cohort):
    from src.phase3_des.runner import Case
    from src.phase3_des.timing import DonorPool
    pool = DonorPool(cohort)
    for sc in ("S0", "S1"):
        for p in cohort:
            k = Case(p, sc, "M3")
            for c in ("C1", "C2", "C3", "C4"):
                for pol in ("TP0", "TP1", "TP2"):
                    assert not k.run(SPECS[c], pol, pool)[2]["introduced"]


def test_all_candidates_share_one_antibiotic_time_in_every_patient(cohort):
    from src.phase3_des.runner import Case
    from src.phase3_des.timing import DonorPool, gated_lag, is_lactate_first, ungated_start
    pool, n = DonorPool(cohort), 0
    for p in cohort:
        if not is_lactate_first(p):
            continue
        k = Case(p, "S1", "M3"); n += 1
        for pol in ("TP0", "TP1", "TP2"):
            runs = {c: k.run(SPECS[c], pol, pool, 4)[0] for c in ("C1", "C2", "C4")}
            a = {c: r.first("IV Antibiotics") for c, r in runs.items()}
            assert max(a.values()) - min(a.values()) < 1e-9
            for r in runs.values():
                f = p.first("F")
                assert f is None or abs(r.first("IV Liquid") - f) < 1e-9
                assert abs(r.first("ER Sepsis Triage") - p.first("S")) < 1e-9
            if pol == "TP0":
                assert abs(a["C1"] - (ungated_start(p) + gated_lag(p))) < 1e-9
    assert n == 649


def test_S0_moves_no_antibiotic_time_in_any_patient(cohort):
    from src.phase3_des.runner import Case
    for p in cohort:
        a = p.first("A")
        for v in ("M1", "M2", "M3"):
            k = Case(p, "S0", v)
            for c in ("C1", "C2", "C3", "C4"):
                t = k.run(SPECS[c])[0]
                assert a is None or abs(t.first("IV Antibiotics") - a) < 1e-9
                assert p.first("F") is None or abs(t.first("IV Liquid") - p.first("F")) < 1e-9


def test_capped_copy_of_the_legacy_loop_equals_the_frozen_code(cohort):
    from src.prep.load import load_event_log
    from src.prep.scope import scope_er_core
    from src.phase3_simulation.evaluate import build_eval_model, _simulate
    from src.legacy_comparison.uncapped import replicate
    m = build_eval_model(scope_er_core(load_event_log()))
    for c in ("C1_resequence_abx_before_lactate", "C2_parallel_lactate_antibiotics",
              "C3_triage_infection_expedite", "C4_eliminate_lactate_from_path"):
        b, k, _ = _simulate(m, c, 1000, 503)
        r = replicate(m, c, 1000, 503, True)
        assert (b["compliance_1h_pct"], k["compliance_1h_pct"], k["median_tta_h"]) == (r["base_1h"], r["cand_1h"], r["cand_median"])


def _phase2(cfg=None):
    import sys
    sys.path.insert(0, str(ROOT / "experiments"))
    from p2_generate import build
    return build(cfg)


def test_phase2_on_the_log(cohort, tmp_path):
    """The derived result, its populations, and the hand-over."""
    import copy
    import pytest
    from src.phase2_diagnosis import artifact, pipeline
    from src.phase3_des import phase2_input as P3
    from src.phase2_diagnosis import pipeline as _pl
    from tests.fixtures import earlier
    cfg0 = _pl.load_config(); cfg0["conditions"] = earlier.register()
    ev, art = _phase2(cfg0)
    by = {c["candidate_name"]: c for c in art["candidates"]}
    assert {r["label"]: r["found_by_generation"] for r in art["comparison_with_submitted"]} == {"C1": True, "C2": True, "C3": False, "C4": True}
    assert {k: by[k]["filtering_status"] for k in ("C1", "C2", "C3", "C4")} == {"C1": "UNKNOWN", "C2": "CONDITIONAL", "C3": "UNKNOWN", "C4": "REJECTED"}
    assert art["counts"]["by_status"]["ACCEPTED"] == 0
    # Both parts of Structural Reach, recomputed from the engine's own patient records.
    both = {p.cid for p in cohort if p.first("L") is not None and p.first("A") is not None}
    seq = {p.cid for p in cohort if p.cid in both and p.first("L") < p.first("A")}
    late = {c for c in seq if next(p for p in cohort if p.cid == c).first("A") > 1 + 1e-9}
    bind = {p.cid for p in cohort if p.cid in seq and p.first("L") > p.first("S")}
    assert seq <= both and (len(both), len(seq), len(late), len(bind), len(late & bind)) == (769, 649, 489, 527, 417)
    pop = by["C2"]["populations"]
    assert (pop["both_recorded"], pop["pattern_patients"], pop["pattern_and_deviation"]["DEV-A1"]) == (769, 649, 489)
    d = {x["deviation_id"]: (x["numerator"], x["denominator"]) for x in art["deviations"]}
    assert d["DEV-A1"] == (809 - 282, 809) and d["DEV-A3"] == (809 - 590, 809)
    # No hypothesis among the claims that led to generation.
    assert by["C2"]["effect_by_structure"]["S0"]["no_op"] and not by["C2"]["effect_by_structure"]["S1"]["no_op"]
    cfg = copy.deepcopy(cfg0)
    cfg["dependencies"]["arcs"] = [a for a in cfg["dependencies"]["arcs"] if a["grade"] != "H"]
    alt = pipeline.run(ev, cfg, submitted=__import__("p2_generate").submitted())
    c2 = next(c for c in alt["candidates"] if c["candidate_name"] == "C2")
    assert c2["origin"] == "generated" and c2["preconditions"] == by["C2"]["preconditions"] and c2["filtering_status"] == "UNKNOWN"
    f = artifact.write(art, tmp_path / "c.json"); a = P3.load(f)
    assert [s.candidate_name for s in P3.eligible_specs(a)] == ["C2"]
    for k in ("C1", "C3", "C4"):
        with pytest.raises(P3.Phase2InputError):
            P3.eligible_spec(a, k)
    # The central register, asked the earlier way, gives the run stored on 16 December.
    old = {c["candidate_id"]: c for c in json.loads((ROOT / "runs/p2_candidates_20261215T221428Z_e1cb4f9_a27d7a6d/candidates.json").read_text())["candidates"]}
    new = {c["candidate_id"]: c for c in json.loads(f.read_text())["candidates"]}
    assert set(old) == set(new)
    for k, o in old.items():
        n = new[k]
        for q in ("candidate_name", "origin", "filtering_status", "status_strict", "ex_ante_scores", "priority", "phase3_eligibility", "effect_by_structure", "transformation_parameters"):
            assert n[q] == o[q], (k, q)
        assert [(r["code"], r["outcome"]) for r in n["constraint_results"]] == [(r["code"], r["outcome"]) for r in o["constraint_results"]]
        assert all(n["populations"][q] == v for q, v in o["populations"].items())


def test_integration_reproduced_the_stored_phase3_numbers():
    for k in ("p3_eligible", "p3_diagnostic"):
        c = json.loads((sorted((ROOT / "runs").glob(k + "_*"))[-1] / "comparison_with_stored_E3.json").read_text())
        assert c["differences"] == [] and c["values_compared"] > 5000
