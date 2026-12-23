"""The closed form for any link, against hand counts and the engine."""
import numpy as np
from src.phase3_des.candidates import Spec
from src.phase3_des.crosslinks import Link
from src.phase3_des.runner import Case
from synthetic.links import KINDS, make
from tests.fixtures.descriptions import A, F, L, R, S, T

NAMES = {"L": L, "F": F, "A": A, "S": S}
yes = lambda p, c: p.first(c) is not None


def test_closed_form_equals_the_engine_on_every_link_and_world():
    for x, y, g in (("L", "A", "S"), ("F", "A", "S"), ("L", "F", "S"), ("A", "F", "S"), ("S", "F", "T")):
        s = Spec("t", "t", "release_dependency", NAMES[x], NAMES[y], min_gap_minutes=5)
        for k, kind in enumerate(KINDS):
            ps, _ = make(kind, x, y, 60, np.random.default_rng([1, k]))
            e = Link(ps, s, g, yes, (("t", 1, "R"),)).effect("TP0", [np.zeros(60, int)], np.ones(60, int))["t"]
            new = [Case.for_link(p, s, "S1", "M3").run(s)[0].first(NAMES[y]) for p in ps]
            assert abs(e - 100 * (np.mean([v <= 1 + 1e-9 for v in new]) - np.mean([p.first(y) <= 1 + 1e-9 for p in ps]))) < 1e-9, (x, y, kind)


def test_nobody_waits_when_both_are_done_together():
    s = Spec("t", "t", "release_dependency", F, A, min_gap_minutes=5)
    ps, truth = make("done_together", "F", "A", 200, np.random.default_rng(3))
    l = Link(ps, s, "S", yes, (("t", 1, "R"),))
    assert not l.seq.any() and np.allclose(truth, [p.first("A") for p in ps])
