"""The guideline layer describes; it never acts."""
from pathlib import Path
import yaml
from src.phase3_des import process

ROOT = Path(__file__).resolve().parents[2]
D = yaml.safe_load((ROOT / "config/clinical_rules.yaml").read_text())
REL = D["relationships"]


def complete(r):
    return r["status"] == "UNKNOWN" or all(r.get(k) for k in ("source", "edition", "population", "type", "status"))


def test_records_are_complete_and_types_are_known():
    assert len({r["id"] for r in REL}) == len(REL)
    for r in REL:
        assert complete(r), r["id"]
        assert r["type"] is None or r["type"] in D["relationship_types"]
        assert {"strength", "certainty", "type"} <= set(r)
    assert not complete({"source": "x", "edition": None, "population": "p", "type": "APPLIES_IF", "status": "supported"})


def test_no_source_makes_lactate_a_hard_prerequisite_and_no_preference_is_an_arc():
    la = [r for r in REL if {"LacticAcid", "IV Antibiotics"} <= set(r["about"])]
    assert la and all(r["type"] != "HARD_PRECEDENCE" for r in la)
    assert not any(b == "L" for b, _g, _f in process.arcs("S0")["A"])
    assert [g for b, g, _f in process.arcs("S1")["A"] if b == "L"] == ["H"]


def test_conflicting_readings_are_both_kept():
    kinds = {r["type"] for r in REL if {"LacticAcid", "IV Antibiotics"} <= set(r["about"])}
    assert {"PREFERRED_PRECEDENCE", "PARALLEL_ALLOWED", "INFORMS_DECISION"} <= kinds


def test_nothing_is_marked_checked_without_a_name():
    assert all(r["checked_by"] is None or str(r["checked_by"]).strip() for r in REL)


def test_engine_code_never_reads_the_relationship_layer():
    for f in (ROOT / "src/phase3_des").glob("*.py"):
        assert "relationships" not in f.read_text(), f
