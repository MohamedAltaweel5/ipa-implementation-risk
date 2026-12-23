"""The closed form used in the bootstrap agrees with hand values and with the engine."""
import numpy as np
import pytest
from src.phase3_des.metrics import met, row
from src.phase3_des.runner import Case
from src.phase3_des.stats import Arrays, simultaneous
from src.phase3_des.timing import DonorPool
from tests.fixtures.patients import patient
from tests.fixtures.specs import SPECS


def cohort():
    g = [patient(f"G{i}", f"R0 T5 S10 L20 A{60 + 7 * i}", i) for i in range(30)]
    d = [patient(f"D{i}", f"R0 T5 S10 A{12 + 4 * i} L300", 100 + i) for i in range(30)]
    return g + d


def test_expected_attainment_by_hand():
    a = Arrays(cohort()); i = np.arange(60)
    # Donor lags 2,6,...,118 min; S at 10, so lag <= 50 is needed: 13 of 30 donors.
    assert a.attain(i, SPECS["C2"], "TP1", 1)[0] == pytest.approx(13 / 30)
    # Own lag 40 + 7i <= 50: i = 0, 1.
    assert a.attain(i, SPECS["C2"], "TP0", 1)[:30].sum() == 2
    assert a.attain(i, None, None, 1)[:30].sum() == 1


def test_closed_form_equals_engine():
    ps = cohort(); a = Arrays(ps); i = np.arange(60); pool = DonorPool(ps, 30)
    for pol, reps in (("TP0", 1), ("TP2", 1), ("TP1", 400)):
        sim = np.mean([[met(row(p, Case(p, "S1").run(SPECS["C2"], pol, pool, r)[0])["tta_r"], 1) for p in ps[:30]] for r in range(reps)])
        assert a.attain(i, SPECS["C2"], pol, 1)[:30].mean() == pytest.approx(sim, abs=0 if reps == 1 else 0.02)


def test_simultaneous_marks_constant_contrasts():
    r = simultaneous({"a": 0.0, "b": 2.0}, {"a": np.zeros(500), "b": np.random.default_rng(0).normal(2, 1, 500)})
    assert r["a"]["by_construction"] and r["b"]["sim95"][0] < 2 < r["b"]["sim95"][1]
