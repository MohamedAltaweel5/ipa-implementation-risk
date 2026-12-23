"""E2 for every link: does the model with this assumed wait still look like unseen patients?
Folds, noise floor, criteria and controls as in e2_fidelity.py. Two measures of fluids are
added with the same limits, because three links act on fluids. Fixed before the run.
Usage: python e2_links.py <candidates.json>"""
import sys
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance
from common import load_patients, new_run, save
from src.phase3_des import fidelity as Fi, phase2_input
from src.phase3_des.process import link_structure
from src.phase3_des.runner import Case

CFG = {"folds": 5, "repeats": 10, "replications": 20, "noise_draws": 200, "variant": "M3", "controls": list(Fi.CONTROLS)}
EXTRA_D, EXTRA_A = ("emd_ttf_r",), ("fluid_3h_R",)
_f, _d = Fi.features, Fi.distance


def features(rows):
    o = _f(rows); v = np.array([r["fluid"] for r in rows if r["fluid"] is not None and r["fluid"] >= 0], float)
    return {**o, "ttf_r": v, "fluid_3h_R": 100 * float(np.mean(v <= 3 + 1e-9))}


def distance(a, b):
    return {**_d(a, b), "emd_ttf_r": wasserstein_distance(a["ttf_r"], b["ttf_r"]), "fluid_3h_R": a["fluid_3h_R"] - b["fluid_3h_R"]}


Fi.features, Fi.distance = features, distance


def work(job):
    rep, S = job; P = load_patients(); real = [Fi.describe(p, Case(p, "S0").run()[0]) for p in P]; lab, rows = Fi.folds(P, rep), []
    for f in range(CFG["folds"]):
        tr, te = np.flatnonzero(lab != f), np.flatnonzero(lab == f)
        rng = lambda *k: np.random.default_rng(np.random.SeedSequence(20261215, spawn_key=(10, rep, f, *k)))
        obs = features([real[i] for i in te]); floor = Fi.noise_floor([real[i] for i in tr], len(te), rng(0), CFG["noise_draws"])
        for si, (nm, x, y, sc, gap) in enumerate(S):
            m = Fi.SimulationModel([P[i] for i in tr], link_structure(sc, x, y, gap) if x else sc, CFG["variant"])
            for ci, c in enumerate([None, *CFG["controls"]]):
                D = [distance(features(m.simulate(len(te), rng(1, si, ci, r), c)), obs) for r in range(CFG["replications"])]
                rows += [{"repeat": rep, "fold": f, "structure": nm, "control": c or "model", "metric": k, "distance": float(np.mean([z[k] for z in D])), "floor95": floor[k]} for k in D[0]]
    return rows


def gate(rows):
    Fi.DIST, Fi.ATT, keep = Fi.DIST + EXTRA_D, Fi.ATT + EXTRA_A, (Fi.DIST, Fi.ATT)
    try:
        return Fi.gate(rows)
    finally:
        Fi.DIST, Fi.ATT = keep


if __name__ == "__main__":
    specs = [s for s in phase2_input.eligible_specs(phase2_input.load(sys.argv[1])) if s.operator == "release_dependency"]
    S = [["no assumed wait", None, None, "S0", 0]] + [[s.candidate_id, s.first, s.target, "S1", s.min_gap_minutes] for s in specs]
    d = new_run("e2_links", {**CFG, "structures": S, "artifact": sys.argv[1]})
    with Pool(2) as pool:
        res = pool.map(work, [(r, S) for r in range(CFG["repeats"])], chunksize=1)
    df = pd.DataFrame([r for a in res for r in a]); df.to_csv(d / "fidelity.csv", index=False)
    g = {f"{s}|{c}": gate(x.to_dict("records")) for (s, c), x in df.groupby(["structure", "control"])}; save(d, "gate.json", g)
    for k, v in g.items():
        bad = [f"{m} {x['folds_passed']}/{x['folds']}" for m, x in v["metrics"].items() if not x["pass"]]
        print(f"{k:75s} {'PASS' if v['passed'] else 'FAIL'}  failed: {', '.join(bad) or '-'}")
    print(d)
