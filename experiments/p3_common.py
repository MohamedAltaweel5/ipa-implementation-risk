"""Run Phase II candidates. Shared by the eligible and the diagnostic entry points."""
from multiprocessing import Pool
import numpy as np, pandas as pd
from common import ROOT, load_patients
from src.phase3_des import metrics as M
from src.phase3_des.fidelity import folds
from src.phase3_des.runner import Case
from src.phase3_des.timing import DonorPool

VARIANT = "M3"
REPS = {"TP0": 1, "TP1": 200, "TP2": 10}
KEYS = ("att_1h_R", "att_3h_R", "att_1h_S", "att_3h_S", "fluid_3h_R", "lactate_recorded", "lactate_recorded_primary", "lactate_3h_S")
STORED = ROOT / "runs/e3_candidates_20261215T211429Z_4aedf54_799e077d"


def replicate(job):
    sc, spec, pol, reps = job
    P = load_patients(); ps = [Case(p, sc, VARIANT) for p in P]; out, keep = [], None
    base = [M.row(c.p, c.run()[0]) for c in ps]
    gated = sc != "S0"
    for r in reps:
        lab = folds(P, r % 10); pools = None
        if pol != "TP0" and gated and spec:
            pools = [DonorPool([p for p, l in zip(P, lab) if l != f]) for f in range(5)]
        rows, br, flips, aff = [], 0, 0, 0
        for i, c in enumerate(ps):
            if not c.plan(spec)[0].affected:
                rows.append(base[i]); continue
            tr, _, b = c.run(spec, pol, pools[lab[i]] if pools else None, r)
            x = M.row(c.p, tr); rows.append(x); br += len(b["introduced"]); aff += 1
            flips += x["lac"] is not None and x["tta_r"] is not None and x["tta_r"] < x["lac"]
        s = M.summarise(rows); pr = [(b["tta_r"] * 60, x["tta_r"] * 60) for b, x in zip(base, rows) if b["primary"]]
        a, b_ = np.array(pr).T; comp = M.wni_components(rows)
        out.append({"scenario": sc, "policy": pol, "rep": r,
                    **{k: s[k]["pct"] for k in KEYS}, **{k + "_num": s[k]["num"] for k in KEYS}, **{k + "_den": s[k]["den"] for k in KEYS},
                    "tta_median": s["tta_r"]["median"], "tta_mean": s["tta_r"]["mean"],
                    "cycle_median": s["cycle_primary"]["median"], "cycle_mean": s["cycle_primary"]["mean"],
                    "improved": int((b_ < a - 1).sum()), "worsened": int((b_ > a + 1).sum()), "unchanged": int((abs(b_ - a) <= 1).sum()),
                    "cross_1h_into": int(((a > 60 + 1e-6) & (b_ <= 60 + 1e-6)).sum()), "cross_1h_out": int(((a <= 60 + 1e-6) & (b_ > 60 + 1e-6)).sum()),
                    "introduced_breaches": br, "wni": M.wni(comp), "wni_n": comp["n"], **{"miss_" + k: v for k, v in comp["missed"].items()},
                    "structurally_changed": aff, "antibiotics_before_lactate_among_changed": flips})
        if r == 0:
            keep = [{"scenario": sc, "policy": pol, **x} for x in rows]
    return out, keep


def execute(specs, cls):
    """Every structure that Phase II asks for is run; none can be left out."""
    jobs = []
    for s in specs:
        assert s.evaluation_class == cls
        for sc in s.structures:
            for pol, k in (REPS if sc != "S0" else {"TP0": 1}).items():
                jobs += [(s, (sc, s, pol, list(range(q, min(q + 50, k))))) for q in range(0, k, 50)]
    jobs += [(None, (sc, None, "TP0", [0])) for sc in sorted({x for s in specs for x in s.structures})]
    with Pool(2) as pool:
        res = pool.map(replicate, [j for _, j in jobs], chunksize=1)
    tag = lambda s: {"evaluation_class": cls if s else "BASELINE", "candidate": s.candidate_name if s else "baseline", "candidate_id": s.candidate_id if s else "baseline",
                     "filtering_status": s.status if s else "", "conditions": " | ".join(s.conditions) if s else ""}
    R = pd.DataFrame([{**tag(s), **x} for (s, _), (a, _) in zip(jobs, res) for x in a]).sort_values(["candidate", "scenario", "policy", "rep"]).reset_index(drop=True)
    pts = pd.DataFrame([{**tag(s), **x} for (s, _), (_, k) in zip(jobs, res) if k for x in k])
    return R, pts


def summarise(R):
    idx = ["evaluation_class", "candidate", "candidate_id", "filtering_status", "conditions", "scenario", "policy"]
    num = [c for c in R.columns if c not in idx + ["rep"]]
    S = R.groupby(idx, as_index=False)[num].mean(); b = S[S.candidate == "baseline"].iloc[0]
    for k in KEYS[:4]:
        S["d_" + k] = S[k] - b[k]
    S["wni_change_pct"] = 100 * (S.wni - b.wni) / b.wni
    S.insert(len(idx), "replications", R.groupby(idx).size().values)
    return S


def compare_with_stored(R):
    """Every column of every replication against the E3 run made before the integration."""
    old = pd.read_csv(STORED / "replications.csv"); n, worst, diffs = 0, 0.0, []
    R = R.assign(candidate=R.candidate.replace("baseline", "N0"))
    for (c, sc, pol), g in R.groupby(["candidate", "scenario", "policy"]):
        o = old[(old.candidate == c) & (old.scenario == sc) & (old.policy == pol)].sort_values("rep").reset_index(drop=True)
        g = g.sort_values("rep").reset_index(drop=True)
        if len(o) != len(g):
            diffs.append(f"{c}/{sc}/{pol}: {len(g)} rows, stored {len(o)}"); continue
        for k in [k for k in o.columns if k not in ("scenario", "candidate", "policy", "rep")]:
            d = float((g[k].astype(float) - o[k].astype(float)).abs().max()); n += len(g); worst = max(worst, d)
            if d > 1e-9:
                diffs.append(f"{c}/{sc}/{pol}/{k}: {d}")
    return {"stored_run": STORED.name, "values_compared": n, "largest_difference": worst, "differences": diffs}
