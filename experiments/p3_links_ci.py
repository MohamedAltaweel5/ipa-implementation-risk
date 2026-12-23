"""TP0, TP1 and TP2 with case-bootstrap intervals for every link. Checks come first.
Usage: python p3_links_ci.py <candidates.json> <p3_links run folder> [B] [M]"""
import sys
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd
from common import ROOT, load_patients, new_run, save
from p3_links import GATE, TARGETS, in_cohort
from src.phase3_des import phase2_input
from src.phase3_des.crosslinks import Link, _Stub, draw
from src.phase3_des.fidelity import folds
from src.phase3_des.process import CODE

ROOT_SEED = 20261218                 # as the stored bootstrap for lactate and antibiotics
G = {}


def init(path):
    P = load_patients(); specs = [s for s in phase2_input.eligible_specs(phase2_input.load(path)) if s.operator == "release_dependency"]
    G["P"], G["stubs"] = P, [_Stub(p.first("A")) for p in P]
    k = lambda s: f"{CODE[s.first]}>{CODE[s.target]}"
    G["links"] = {s.candidate_id: Link(P, s, GATE[k(s)], in_cohort, TARGETS[CODE[s.target]]) for s in specs}
    c2 = next(s for s in specs if k(s) == "L>A")
    G["links"]["check: any earlier record"] = Link(P, replace(c2, min_gap_minutes=1e-6), "S", in_cohort, TARGETS["A"], floor=False)


def one(a):
    b, m = a; w, labs = draw(G["stubs"], ROOT_SEED, b, m); out = {"draw": b}
    for c, l in G["links"].items():
        for pol in ("TP0", "TP1", "TP2"):
            e = l.effect(pol, labs if pol != "TP0" else labs[:1], w)
            for n, _, _ in l.targets:
                out[f"{c}|{pol}|{n}"] = np.nan if e is None else e[n]
    return out


if __name__ == "__main__":
    path, links = sys.argv[1], Path(sys.argv[2]); B, M = int(sys.argv[3]) if len(sys.argv) > 3 else 2000, int(sys.argv[4]) if len(sys.argv) > 4 else 10
    d = new_run("p3_links_ci", {"artifact": path, "engine_run": links.name, "B": B, "M": M, "seed": ROOT_SEED}); init(path); P = G["P"]; one_w = np.ones(len(P), int)
    labs = [folds(P, r) for r in range(10)]; T = pd.read_csv(links / "results.csv"); T = T[(T.scenario == "S1") & (T.added_delay_min == 0)]
    point, bad, chk = {}, [], {}
    for c, l in G["links"].items():
        for pol in ("TP0", "TP1", "TP2"):
            e = l.effect(pol, labs, one_w)
            for n, _, _ in l.targets:
                point[f"{c}|{pol}|{n}"] = None if e is None else e[n]
                g = T[(T.candidate == c) & (T.policy == pol) & (T.target == n)]
                if e is None or not len(g):
                    continue
                dd = abs(e[n] - g.change_pp.iloc[0]); chk[f"{c}|{pol}|{n}"] = dd
                if dd > (0.15 if pol == "TP1" else 1e-9):       # TP1: Monte Carlo error of 200 engine draws
                    bad.append(f"{c}|{pol}|{n}: {dd}")
    old = pd.read_csv(ROOT / "runs/p3_crossfit_ci_20261218T182857Z_a5edb96_8c4573a2/draws.csv.gz").sort_values("draw").head(50)
    nm = {"1h_registration": "att_1h_R", "3h_registration": "att_3h_R", "1h_sepsis_triage": "att_1h_S", "3h_sepsis_triage": "att_3h_S"}
    mine = [one((int(b), 10)) for b in old.draw]
    for pol in ("TP1", "TP2"):
        for n, o in nm.items():
            dd = float(max(abs(np.array([r[f"check: any earlier record|{pol}|{n}"] for r in mine]) - old[f"C2|{pol}|{o}"].values))); chk[f"stored bootstrap, 50 draws|{pol}|{n}"] = dd
            if dd > 1e-9:
                bad.append(f"stored bootstrap {pol} {n}: {dd}")
    save(d, "checks.json", {"passed": not bad, "failures": bad, "differences": chk}); print("checks", "passed" if not bad else bad)
    if bad:
        raise SystemExit(1)
    with Pool(2, initializer=init, initargs=(path,)) as pool:
        D = pd.DataFrame(pool.map(one, [(b, M) for b in range(B)], chunksize=20))
    D.to_csv(d / "draws.csv.gz", index=False); out = []
    for k in D.columns[1:]:
        c, pol, n = k.split("|")
        if c.startswith("check") or point[k] is None:
            continue
        x = D[k].dropna().values
        out.append({"candidate": c, "policy": pol, "target": n, "change_pp": point[k], "lo": np.percentile(x, 2.5), "hi": np.percentile(x, 97.5), "draws_used": len(x)})
    S = pd.DataFrame(out); S.to_csv(d / "summary.csv", index=False); print(S.round(2).to_string(index=False)); print(d)
