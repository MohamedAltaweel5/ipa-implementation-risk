"""Reporting tables for lactate and antibiotics under the central conditions. No new method:
the approved definitions, engine, folds and seeds, with counts that the other runs do not print.
  1 C2, patient by patient: earlier, later, into and out of the 1-h target, for TP0, TP1, TP2
  2 C1, C3 and C4 (DIAGNOSTIC) with the same patients as C2: antibiotics and lactate, S0 and S1
  3 C2 minus C3 on the same bootstrap draws, with simultaneous intervals (max-|t|, Bonferroni)
  4 The stored E2 result read at other pass limits. 90% stays the rule; the rest is information.
Usage: python p3_reporting.py <candidates.json> <p3_links run> <p3_links_ci run> <e2_links run>"""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from common import load_patients, new_run, save
from p3_links import GATE, REPS, TARGETS, in_cohort, job, own_lag
from src.phase3_des import phase2_input
from src.phase3_des.crosslinks import Link, _Stub, draw
from src.phase3_des.fidelity import ATT_LIMIT, folds
from src.phase3_des.metrics import row, summarise
from src.phase3_des.runner import Case
from src.phase3_des.timing import in_sequence

ROOT_SEED, B, M = 20261218, 2000, 10     # as p3_links_ci.py
LIMITS = (0.80, 0.85, 0.90, 0.95)
G = {}


def init(path):
    P = load_patients(); c2 = phase2_input.eligible_spec(phase2_input.load(path), "C2")
    G["stubs"] = [_Stub(p.first("A")) for p in P]; G["link"] = Link(P, c2, GATE["L>A"], in_cohort, TARGETS["A"])
    G["out"] = np.array([p.attrs.get("InfectionSuspected") is not True for p in P])


def pair(labels, w):
    """C2 and C3 effects, percentage points. C3 leaves patients without the flag as recorded."""
    l = G["link"]; base = {n: np.where(l.cohort, l.y - (l.s if o == "S" else 0.0) <= h + 1e-9, 0) for n, h, o in l.targets}; ww = w * l.cohort; o = {}
    for pol in ("TP0", "TP1", "TP2"):
        acc = {}
        for lab in (labels if pol != "TP0" else labels[:1]):
            v = l.values(pol, lab, w)
            for n in base:
                d = (v[n] - base[n]) * ww
                acc.setdefault(("C2", n), []).append(100 * d.sum() / ww.sum()); acc.setdefault(("C3", n), []).append(100 * d[~G["out"]].sum() / ww.sum())
        o.update({f"{c}|{pol}|{n}": float(np.mean(a)) for (c, n), a in acc.items()})
    return o


def one(b):
    w, labs = draw(G["stubs"], ROOT_SEED, b, M)
    return {"draw": b, **pair(labs, w)}


if __name__ == "__main__":
    path, links, ci, e2 = sys.argv[1], *map(Path, sys.argv[2:5]); art = phase2_input.load(path)
    d = new_run("p3_reporting", {"artifact": path, "links": links.name, "ci": ci.name, "e2": e2.name, "B": B, "M": M, "seed": ROOT_SEED, "limits": LIMITS})
    P = load_patients(); init(path); c2 = phase2_input.eligible_spec(art, "C2"); bad = []

    # 1 ---- patient by patient
    T = pd.read_csv(links / "results.csv"); T = T[(T.candidate == c2.candidate_id) & (T.scenario == "S1") & (T.added_delay_min == 0)]; rows = []
    nb = {p.cid for p in P if in_cohort(p, "A") and in_sequence(p, "L", "A", c2.min_gap_minutes) and p.first("L") <= p.first("S")}
    with Pool(2) as pool:
        res = pool.map(job, [(c2, "S1", pol, list(range(n)), 0) for pol, n in REPS.items()], chunksize=1)
    for _, _, pol, _, (m, (idx, _, b0, new)), _ in res:
        s = T[(T.policy == pol) & (T.target == "1h_registration")].iloc[0]
        bad += [f"1 {pol} {k}" for k, u in (("earlier", m["earlier"]), ("later", m["later"]), ("after", m["1h_registration_after"])) if abs(u - s[k]) > 1e-9]
        dt = {P[i].cid: 60 * (n - b) for i, b, n in zip(idx, b0, new)}
        rows.append({"policy": pol, "cohort": m["cohort"], "earlier_over_1min": m["earlier"], "later_over_1min": m["later"], "within_1min": m["cohort"] - m["earlier"] - m["later"],
                     "exactly_unchanged_rep0": sum(abs(v) < 1e-6 for v in dt.values()), "into_1h": m["entered"], "out_of_1h": m["left"],
                     "lactate_at_or_before_sepsis_triage": len(nb), "of_these_earlier_rep0": sum(dt[c] < -1 for c in nb), "of_these_later_rep0": sum(dt[c] > 1 for c in nb)})
        if pol == "TP0":     # deterministic: order after the release, and how much of the time to antibiotics it removes
            q = [(P[i], b, n) for i, b, n in zip(idx, b0, new) if in_sequence(P[i], "L", "A", c2.min_gap_minutes)]; late = [(60 * (b - n), 60 * b) for _, b, n in q if b > 1]
            save(d, "c2_order_and_share.json", {"in_sequence": len(q), "antibiotics_before_recorded_lactate": sum(n < p.first("L") - 1e-9 for p, _, n in q),
                 "late_in_sequence": len(late), "median_minutes_removed": float(np.median([x for x, _ in late])), "median_minutes_registration_to_antibiotics": float(np.median([y for _, y in late]))})
    pd.DataFrame(rows).to_csv(d / "c2_patients.csv", index=False); print(pd.DataFrame(rows).T.to_string())

    # 2 ---- the three diagnostic candidates
    out = []
    for s in [c2] + phase2_input.diagnostic_specs(art, ["C1", "C3", "C4"]):
        for sc in ("S0", "S1"):
            tr = [Case.for_link(p, s, sc, "M3") for p in P]; ran = [c.run(s) for c in tr]; z = summarise([row(p, t) for p, (t, _, _) in zip(P, ran)])
            out.append({"candidate": s.candidate_name, "status": s.status, "structure": sc, "patients_changed": sum(r.affected for _, r, _ in ran), **{f"{k}_{q}": z[k][q] for k in ("att_1h_R", "att_3h_R", "att_1h_S", "att_3h_S", "lactate_recorded_primary", "lactate_3h_S") for q in ("num", "den", "pct")}})
    D = pd.DataFrame(out); D.to_csv(d / "candidates_c1_to_c4.csv", index=False); print(D.T.to_string())

    # 3 ---- C2 minus C3
    pt = pair([folds(P, r) for r in range(10)], np.ones(len(P), int)); S = pd.read_csv(ci / "summary.csv").set_index(["candidate", "policy", "target"])
    for pol in ("TP0", "TP1", "TP2"):
        for n, _, _ in TARGETS["A"]:
            if abs(pt[f"C2|{pol}|{n}"] - S.loc[(c2.candidate_id, pol, n), "change_pp"]) > 1e-9: bad.append(f"3 point {pol} {n}")
    with Pool(2, initializer=init, initargs=(path,)) as pool:
        R = pd.DataFrame(pool.map(one, range(B), chunksize=20)).sort_values("draw")
    old = pd.read_csv(ci / "draws.csv.gz").sort_values("draw")
    for pol in ("TP1", "TP2"):
        for n, _, _ in TARGETS["A"]:
            if np.abs(R[f"C2|{pol}|{n}"].values - old[f"{c2.candidate_id}|{pol}|{n}"].values).max() > 1e-9: bad.append(f"3 draws {pol} {n}")
    keys = [(pol, n) for pol in ("TP1", "TP2") for n, _, _ in TARGETS["A"]]
    X = np.column_stack([R[f"C2|{p}|{n}"] - R[f"C3|{p}|{n}"] for p, n in keys]); q = np.array([pt[f"C2|{p}|{n}"] - pt[f"C3|{p}|{n}"] for p, n in keys]); se = X.std(0, ddof=1)
    crit = float(np.quantile(np.abs((X - X.mean(0)) / se).max(1), 0.95)); a = 0.05 / len(keys)
    C = pd.DataFrame([{"policy": p, "target": n, "point": q[i], "lo": np.quantile(X[:, i], .025), "hi": np.quantile(X[:, i], .975), "maxt_lo": q[i] - crit * se[i], "maxt_hi": q[i] + crit * se[i],
                       "bonf_lo": np.quantile(X[:, i], a / 2), "bonf_hi": np.quantile(X[:, i], 1 - a / 2), "min_draw": X[:, i].min()} for i, (p, n) in enumerate(keys)])
    C.to_csv(d / "c2_minus_c3.csv", index=False); print(C.round(3).to_string())
    tp0 = max(abs(pt[f"C2|TP0|{n}"] - pt[f"C3|TP0|{n}"]) for n, _, _ in TARGETS["A"])

    # 4 ---- pass limits, from the stored folds
    g = json.loads((e2 / "gate.json").read_text()); L = []
    for k, v in g.items():
        name, ctl = k.split("|"); r = {"structure": name, "control": ctl, "lowest_folds": min(x["folds_passed"] for x in v["metrics"].values())}
        for t in LIMITS:
            r[f"pass_at_{int(100 * t)}"] = all(x["folds_passed"] / x["folds"] >= t - 1e-12 and abs(x.get("pooled_error_points", 0)) <= ATT_LIMIT for x in v["metrics"].values())
        if r["pass_at_90"] != v["passed"]: bad.append(f"4 {k}")
        L.append(r)
    L = pd.DataFrame(L); L.to_csv(d / "e2_pass_limits.csv", index=False); print(L.to_string())
    save(d, "checks.json", {"passed": not bad, "failures": bad, "maxt_critical_value": crit, "c2_minus_c3_tp0_largest": tp0, "draws": B})
    print("critical", crit, "TP0 largest", tp0, "checks", "passed" if not bad else bad); print(d)
