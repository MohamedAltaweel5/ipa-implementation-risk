"""Synthetic patients with a KNOWN answer. Independent of src/phase3_des except for the
record type. Each scenario returns recorded patients and, separately, the antibiotic
times that would truly have occurred without a wait for lactate.

All times in minutes before conversion. Parameters are arbitrary round numbers; they
are not fitted to the hospital log.
"""
import numpy as np
from src.phase3_des.process import Event, Patient


def _pack(S, L, A):
    out = []
    for i, (s, l, a) in enumerate(zip(S, L, A)):
        ev = sorted([("R", 0.0), ("T", s / 2), ("S", s), ("L", l), ("A", a)], key=lambda x: x[1])
        out.append(Patient(f"p{i}", tuple(Event(c, 1, t / 60) for c, t in ev), {"InfectionSuspected": True}, i))
    return out


def make(kind, n, rng):
    ln = lambda med, sg: med * np.exp(sg * rng.normal(size=n))
    S = rng.uniform(5, 15, n)
    x = ln(40, .8)                                  # the patient's own lag
    if kind == "gate_own_lag":                      # every patient waits for lactate
        L = S + ln(30, .6); A = L + x; truth = S + x
    elif kind == "gate_random_exemption":           # a random fifth is exempt: fair donors
        free = rng.random(n) < .2
        l = S + ln(30, .6)
        A = np.where(free, S + x, l + x); L = np.where(free, A + 5, l); truth = S + x
    elif kind == "no_gate_shared_trigger":          # a physician review starts both records
        H = S + ln(40, .8); L = H + rng.uniform(0, 20, n); A = H + rng.uniform(5, 60, n); truth = A
    elif kind == "no_gate_independent_race":        # lactate is early but irrelevant
        L = S + ln(12, .6); A = S + ln(80, .8); truth = A
    elif kind == "half_gated":                      # half truly wait, half do not
        g = rng.random(n) < .5
        L = S + ln(30, .6); A = np.where(g, L + x, np.maximum(S + x, L + .1)); truth = np.where(g, S + x, A)
    elif kind == "gate_fast_donors":                # exempt patients are systematically faster
        free = rng.random(n) < .2
        x = np.where(free, x / 4, x); l = S + ln(30, .6)
        A = np.where(free, S + x, l + x); L = np.where(free, A + 5, l); truth = S + x
    elif kind == "gate_slow_donors":                # a redesign that makes things worse
        free = rng.random(n) < .2
        x = np.where(free, x * 5, x); l = S + ln(30, .6)
        A = np.where(free, S + x, l + x); L = np.where(free, A + 5, l); truth = S + x
    else:
        raise ValueError(kind)
    return _pack(S, L, A), truth / 60


KINDS = {"gate_own_lag": "SY-1", "gate_random_exemption": "SY-1", "no_gate_shared_trigger": "SY-2",
         "no_gate_independent_race": "SY-2", "half_gated": "SY-3", "gate_fast_donors": "SY-9", "gate_slow_donors": "SY-7"}
