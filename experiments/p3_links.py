"""Phase III for every plain release of a wait that Phase II delivers, each link on its own.
Usage: python p3_links.py <candidates.json>

S0: the target did not wait for the first step. S1: it did. Neither is known from the log.
Numbers are conditional modelled timing changes, not predictions of clinical effect.
"""
import json, sys
from dataclasses import replace
from multiprocessing import Pool
import numpy as np, pandas as pd
from common import load_patients, new_run, save
from src.phase3_des import phase2_input
from src.phase3_des.fidelity import folds
from src.phase3_des.metrics import met
from src.phase3_des.process import CODE, build, link_structure, name
from src.phase3_des.runner import Case
from src.phase3_des.timing import DonorPool, PoolTooSmall, donor_after, in_sequence

VARIANT = "M3"
REPS = {"TP0": 1, "TP1": 200, "TP2": 10}
TARGETS = {"A": (("1h_registration", 1, "R"), ("3h_registration", 3, "R"), ("1h_sepsis_triage", 1, "S"), ("3h_sepsis_triage", 3, "S")), "F": (("3h_registration", 3, "R"),)}
GATE = {"L>A": "S", "F>A": "S", "L>F": "S", "A>F": "S", "S>F": "T"}   # donors: target recorded next after this step
BOOT, SEED = 2000, 20261223


def in_cohort(p, y):
    t = p.first(y)
    return t is not None and t >= 0 and (y != "A" or (p.first("S") is not None and t >= p.first("S") - 1e-9))


def own_lag(p, spec):
    x, y = CODE[spec.first], CODE[spec.target]
    g, t = build(p, link_structure("S0", spec.first, spec.target, spec.min_gap_minutes), "M1")
    return p.first(y) - max(max(t[q] for q in g[name(y)].parents), p.first(x), 0.0)


def hits(times, ps, y):
    """target name -> 0/1 per cohort patient."""
    return {n: np.array([met(v - (p.first("S") if o == "S" else 0.0), h) for v, p in zip(times, ps)], int) for n, h, o in TARGETS[y]}


def job(a):
    spec, sc, pol, reps, extra = a
    P = load_patients(); y = CODE[spec.target]; key = f"{CODE[spec.first]}>{y}"
    idx = [i for i, p in enumerate(P) if in_cohort(p, y)]; ps = [P[i] for i in idx]
    cs = [Case.for_link(p, spec, sc, VARIANT) for p in ps]
    base = [c.run()[0].first(spec.target) for c in cs]
    assert max(abs(b - p.first(y)) for b, p in zip(base, ps)) < 1e-9          # the baseline is the record
    seq = [p for p in P if in_sequence(p, CODE[spec.first], y, spec.min_gap_minutes) and in_cohort(p, y)]
    lags = {p.cid: own_lag(p, spec) for p in seq}
    out, first = [], None
    for r in reps:
        pools = None
        if pol != "TP0" and sc == "S1":
            lab = folds(P, r % 10)
            tr = [[p for p, l in zip(P, lab) if l != f] for f in range(5)]
            try:
                pools = [DonorPool(t, donor_lag=donor_after(GATE[key], y), gated=[lags[p.cid] for p in t if p.cid in lags]) for t in tr]
            except PoolTooSmall as e:
                return spec.candidate_id, sc, pol, extra, None, str(e)
        new = []
        for i, c in zip(idx, cs):
            t, res, b = c.run(spec, pol, pools[lab[i]] if pools else None, r, overhead=extra / 60)
            new.append(t.first(spec.target))
        h0, h1 = hits(base, ps, y), hits(new, ps, y); d = (np.array(new) - np.array(base)) * 60
        out.append({**{f"{k}_before": int(h0[k].sum()) for k in h0}, **{f"{k}_after": int(h1[k].sum()) for k in h1}, "cohort": len(ps),
                    "changed_order": sum(c.plan(spec)[0].affected for c in cs), "earlier": int((d < -1).sum()), "later": int((d > 1).sum()),
                    "entered": int(((h1[list(h1)[0]] == 1) & (h0[list(h0)[0]] == 0)).sum()), "left": int(((h1[list(h1)[0]] == 0) & (h0[list(h0)[0]] == 1)).sum())})
        if first is None:
            first = (idx, {k: (h0[k], h1[k]) for k in h0}, base, new)
    return spec.candidate_id, sc, pol, extra, (pd.DataFrame(out).mean().to_dict(), first), None


def interval(first, k, n_cases=1050):
    """Case bootstrap of the paired difference, percentage points. TP0 only: no donors."""
    idx, h, *_ = first; m = np.zeros(n_cases); d = np.zeros(n_cases); m[idx] = 1; d[idx] = h[k][1] - h[k][0]
    w = np.random.default_rng(SEED).multinomial(n_cases, np.full(n_cases, 1 / n_cases), BOOT)
    return [round(float(q), 2) for q in np.percentile(100 * (w @ d) / (w @ m), [2.5, 97.5])]


if __name__ == "__main__":
    art = phase2_input.load(sys.argv[1])
    specs = [s for s in phase2_input.eligible_specs(art) if s.operator == "release_dependency" and not s.attribute]
    d = new_run("p3_links", {"artifact": sys.argv[1], "artifact_sha256": art["content_sha256"], "numbers": art["numbers"], "replications": REPS, "bootstrap": BOOT, "candidates": [vars(s) for s in specs]})
    jobs = [(s, "S0", "TP0", [0], 0) for s in specs]
    jobs += [(s, "S1", pol, list(range(n)), 0) for s in specs for pol, n in REPS.items()]
    jobs += [(s, "S1", "TP0", [0], m) for s in specs for m in range(1, 31)]                       # added delay, minutes
    alt = [replace(s, candidate_id=f"{s.candidate_id} @ together={g:g}", min_gap_minutes=g) for s in specs for g in (0.001, 1, 2, 10)]
    jobs += [(s, "S1", "TP0", [0], 0) for s in alt]
    with Pool(2) as pool:
        res = pool.map(job, jobs, chunksize=1)
    rows, times = [], []
    for (s, sc, pol, _, extra), (cid, _, _, _, r, why) in zip(jobs, res):
        if r is None:
            rows.append({"candidate": cid, "scenario": sc, "policy": pol, "added_delay_min": extra, "not_run": why}); continue
        m, first = r
        for k, _, _ in TARGETS[CODE[s.target]]:
            row = {"candidate": cid, "scenario": sc, "policy": pol, "added_delay_min": extra, "target": k, "cohort": int(m["cohort"]), "before": m[f"{k}_before"], "after": m[f"{k}_after"],
                   "change_pp": 100 * (m[f"{k}_after"] - m[f"{k}_before"]) / m["cohort"], **{q: m[q] for q in ("changed_order", "earlier", "later")}}
            if pol == "TP0" and not extra:
                row["lo"], row["hi"] = interval(first, k)
            rows.append(row)
        if pol == "TP0" and not extra and "@" not in cid:
            P = load_patients()
            times += [{"candidate": cid, "scenario": sc, "case": P[i].cid, "recorded_min": b * 60, "modelled_min": n * 60} for i, b, n in zip(first[0], first[2], first[3])]
    T = pd.DataFrame(rows); T.to_csv(d / "results.csv", index=False); pd.DataFrame(times).to_csv(d / "patients_tp0.csv.gz", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    main = T[(T.added_delay_min == 0) & ~T.candidate.str.contains("@")]
    print(main.round(2).to_string(index=False))
    print(T[T.candidate.str.contains("@")].round(2)[["candidate", "target", "before", "after", "change_pp", "changed_order"]].to_string(index=False))
    b = {}
    for (c, k), g in T[(T.policy == "TP0") & (T.scenario == "S1") & ~T.candidate.str.contains("@")].groupby(["candidate", "target"]):
        z = g[g.change_pp <= 0].added_delay_min; b[f"{c} | {k}"] = int(z.min()) if len(z) else None
    save(d, "added_delay_that_cancels_the_gain_min.json", b); print(json.dumps(b, indent=1)); print(d)
