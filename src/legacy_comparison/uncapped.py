"""E5 only. The published simulation with its one-sided cap made optional.

The frozen package hard-codes `min(baseline, candidate)`. This module repeats its
sampling loop line for line, calls its own helpers, and consumes the same random
numbers. With cap=True it must reproduce the frozen results exactly (tested).
It is a diagnosis of the published method, not a simulation engine.
"""
from __future__ import annotations
import numpy as np

from ..phase3_simulation.evaluate import ABX, LAC, _candidate_plan, _sample_abx_delay


def new_time(acts, times, model, rng, anchor, cap):
    base = times[acts.index(ABX)]
    if LAC not in acts:
        return base
    li, ai = acts.index(LAC), acts.index(ABX)
    if times[ai] <= times[li]:
        return base
    k = (li if anchor == "before_lactate" else min(li, ai)) - 1
    if k < 0:
        return base
    cand = times[k] + _sample_abx_delay(model, acts[k], rng)
    return float(min(base, cand)) if cap else float(cand)


def replicate(model, cand_id, n, seed, cap):
    """Attainment at 1 h and 3 h, median and mean hours, for baseline and candidate,
    with numerators and the split by affected patients."""
    rng = np.random.default_rng(seed)
    cases = model["cases"]
    pick = rng.integers(len(cases), size=n)
    anchor, gate, _ = _candidate_plan(cand_id)
    b, c, aff = [], [], []
    for i in pick:
        acts, times, inf = cases[i]
        if ABX not in acts:
            continue
        base = times[acts.index(ABX)]
        applies = gate != "infection" or bool(inf)
        b.append(base); c.append(new_time(acts, times, model, rng, anchor, cap) if applies else base)
        aff.append(applies and LAC in acts and times[acts.index(LAC)] < base)
    b, c, aff = np.array(b) / 3600, np.array(c) / 3600, np.array(aff)
    return {"n": len(b), "affected": int(aff.sum()),
            "base_1h": 100 * np.mean(b <= 1), "cand_1h": 100 * np.mean(c <= 1),
            "base_3h": 100 * np.mean(b <= 3), "cand_3h": 100 * np.mean(c <= 3),
            "base_median": np.median(b), "cand_median": np.median(c), "base_mean": b.mean(), "cand_mean": c.mean(),
            "improved": int((c < b - 1 / 60).sum()), "worsened": int((c > b + 1 / 60).sum()),
            "cand_1h_affected": 100 * np.mean(c[aff] <= 1), "cand_1h_unaffected": 100 * np.mean(c[~aff] <= 1)}


def exact(model, cand_id, cap, target=1.0):
    """Expected attainment over every case and every pool value: no Monte Carlo error."""
    anchor, gate, _ = _candidate_plan(cand_id)
    tot, aff_tot, aff_n, n, worse = 0.0, 0.0, 0, 0, 0.0
    for acts, times, inf in model["cases"]:
        if ABX not in acts:
            continue
        n += 1
        ai = acts.index(ABX); base = times[ai]; p = float(base / 3600 <= target)
        if (gate != "infection" or bool(inf)) and LAC in acts and times[acts.index(LAC)] < base:
            li = acts.index(LAC); k = (li if anchor == "before_lactate" else min(li, ai)) - 1
            if k >= 0:
                pool = model["abx_arrival"].get(acts[k], model["global_abx_pool"])
                t = times[k] + pool
                worse += float(np.mean(t > base + 60))
                if cap:
                    t = np.minimum(base, t)
                p = float(np.mean(t / 3600 <= target))
            aff_tot += p; aff_n += 1
        tot += p
    return {"n": n, "pct": 100 * tot / n, "affected_n": aff_n, "affected_pct": 100 * aff_tot / aff_n,
            "unaffected_pct": 100 * (tot - aff_tot) / (n - aff_n), "share_of_affected_draws_later_than_recorded": worse / aff_n}
