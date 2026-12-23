"""Outcome measures, always as numerator and denominator.

Cohorts
  all       every case in the log
  primary   recorded first antibiotics inside the emergency window and not before
            registration. Patients without a recorded administration have no
            time-to-antibiotics and are counted separately, never scored as met or missed.
"""
from __future__ import annotations
import numpy as np

from .process import CODE

EPS = 1e-9                           # an interval of exactly the target counts as met


def met(x, target):
    return None if x is None or x != x else bool(x <= target + EPS)


def first_times(trace) -> dict:
    out = {}
    for e in trace.visible():
        out.setdefault(CODE[e.activity], e.event_time)
    return out


def row(p, trace) -> dict:
    """Patient-level record from one executed trace."""
    f = first_times(trace)
    ends = [e.event_time for e in trace.visible() if e.event_time >= 0]
    a, s = f.get("A"), f.get("S")
    primary = a is not None and a >= 0 and s is not None and a >= s - EPS
    return {
        "case": p.cid, "primary": primary,
        "tta_r": a if primary else None,
        "tta_s": a - s if primary else None,
        "lac": f.get("L"), "lac_s": f["L"] - s if "L" in f and s is not None else None,
        "fluid": f.get("F"), "cycle": max(ends), "n_lac": trace.count("LacticAcid"),
        "screened": s is not None,
    }


def rate(flags) -> dict:
    v = [x for x in flags if x is not None]
    return {"num": int(sum(v)), "den": len(v), "pct": 100 * sum(v) / len(v) if v else None}


def summarise(rows) -> dict:
    pr = [r for r in rows if r["primary"]]
    q = lambda k, rs: np.array([r[k] for r in rs if r[k] is not None], float)
    out = {
        "att_1h_R": rate([met(r["tta_r"], 1) for r in pr]),
        "att_3h_R": rate([met(r["tta_r"], 3) for r in pr]),
        "att_1h_S": rate([met(r["tta_s"], 1) for r in pr]),
        "att_3h_S": rate([met(r["tta_s"], 3) for r in pr]),
        "fluid_3h_R": rate([met(r["fluid"], 3) for r in rows if r["fluid"] is not None]),
        "lactate_recorded": rate([r["n_lac"] > 0 for r in rows]),
        "lactate_recorded_primary": rate([r["n_lac"] > 0 for r in pr]),
        "lactate_3h_S": rate([met(r["lac_s"], 3) for r in rows if r["lac_s"] is not None]),
        "screened": rate([r["screened"] for r in rows]),
    }
    for k, rs in (("tta_r", pr), ("tta_s", pr), ("cycle", rows), ("cycle_primary", pr)):
        v = q(k.replace("_primary", ""), rs)
        out[k] = {"n": len(v), "median": float(np.median(v)), "mean": float(v.mean())} if len(v) else None
    return out


# --- Weighted Non-compliance Index -------------------------------------------------
WNI_WEIGHTS = {"antibiotics_1h": 1.0, "fluids_3h": 0.5, "lactate_recorded": 0.5, "screening": 1.0}


def wni_components(rows) -> dict:
    """Non-compliant shares on ONE common cohort: primary patients who also have a
    recorded fluid event, so that every component is defined for every patient."""
    c = [r for r in rows if r["primary"] and r["fluid"] is not None]
    n = len(c)
    miss = {
        "antibiotics_1h": sum(not met(r["tta_r"], 1) for r in c),
        "fluids_3h": sum(not met(r["fluid"], 3) for r in c),
        "lactate_recorded": sum(r["n_lac"] == 0 for r in c),
        "screening": sum(not r["screened"] for r in c),
    }
    return {"n": n, "missed": miss, "share": {k: v / n for k, v in miss.items()}}


def wni(comp: dict, weights=None) -> float:
    w = weights or WNI_WEIGHTS
    return sum(w[k] * comp["share"][k] for k in w)
