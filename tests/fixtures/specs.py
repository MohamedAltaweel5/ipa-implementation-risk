"""Operator tests need specifications without running Phase II. The labels are local to the tests."""
from src.phase3_des.candidates import Spec

_mk = lambda n, op, a=None: Spec(f"test:{n}", n, op, "LacticAcid", "IV Antibiotics", a)
SPECS = {"C1": _mk("C1", "resequence"), "C2": _mk("C2", "release_dependency"),
         "C3": _mk("C3", "release_dependency", "InfectionSuspected"), "C4": _mk("C4", "remove_activity"), "N0": None}
LABELS = ("C1", "C2", "C3", "C4")
