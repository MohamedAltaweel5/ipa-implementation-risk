"""The synthetic worlds of generator.py for any link, plus two worlds in which the two steps are
done together. The arithmetic of a world does not change with the names of the steps."""
import numpy as np
from src.phase3_des.process import Event, Patient
from . import generator as G

NEW = {"done_together": "SY-10", "mostly_together": "SY-11"}
KINDS = {**G.KINDS, **NEW}


def base(kind, n, rng):
    if kind not in NEW:
        return G.make(kind, n, rng)
    ln = lambda med, sg: med * np.exp(sg * rng.normal(size=n))
    S = rng.uniform(5, 15, n); H = S + ln(60, .8)
    if kind == "done_together":                     # one start, two records; nobody waits
        L = H; A = H + rng.uniform(0, 4, n); truth = A
    else:                                           # 60% as above; 40% truly wait
        w = rng.random(n) < .4; x = ln(40, .8); l = S + ln(30, .6)
        L = np.where(w, l, H); A = np.where(w, l + x, H + rng.uniform(0, 4, n)); truth = np.where(w, S + x, A)
    return G._pack(S, L, A), truth / 60


def make(kind, first, target, n, rng):
    """first, target: codes. The gate is sepsis triage, or ER triage if sepsis triage is `first`."""
    ps, truth = base(kind, n, rng); out = []
    for p in ps:
        t = {e.code: e.time for e in p.events}
        ev = [("R", 0.0), ("T", t["S"])] if first == "S" else [("R", 0.0), ("T", t["T"]), ("S", t["S"])]
        ev = sorted(ev + [(first, t["L"]), (target, t["A"])], key=lambda z: z[1])
        out.append(Patient(p.cid, tuple(Event(c, 1, h) for c, h in ev), dict(p.attrs), p.index))
    return out, truth
