"""E7 for every link: worlds whose answer is known, with and without the 'already together'
condition. The engine is compared with the closed form on part of the cohorts."""
import sys
from dataclasses import replace
from multiprocessing import Pool
import numpy as np, pandas as pd
from common import ROOT, new_run, save
from p3_links import GATE, TARGETS
from src.phase3_des import phase2_input
from src.phase3_des.crosslinks import Link
from src.phase3_des.fidelity import folds
from src.phase3_des.metrics import met
from src.phase3_des.process import CODE
from src.phase3_des.runner import Case
from synthetic.links import KINDS, make

CFG = {"patients": 1500, "cohorts": 60, "engine_check": {"cohorts": 2, "patients": 1500}}


def work(a):
    s, k, kind = a; x, y = CODE[s.first], CODE[s.target]; n, h, _ = TARGETS[y][0]; rows, worst = [], 0.0
    for r in range(CFG["cohorts"]):
        ps, truth = make(kind, x, y, CFG["patients"], np.random.default_rng([20261215, k, r])); w = np.ones(len(ps), int)
        yes = lambda p, c: p.first(c) is not None
        obs = np.array([p.first(y) for p in ps]); rec = {"candidate": s.candidate_id, "kind": kind, "cohort": r, "true_effect": 100 * (np.mean(truth <= h) - np.mean(obs <= h))}
        for tag, g in (("", s.min_gap_minutes), (" (condition off)", 1e-6)):
            l = Link(ps, replace(s, min_gap_minutes=g), GATE[f"{x}>{y}"], yes, ((n, h, "R"),))
            for pol in ("TP0", "TP1", "TP2"):
                e = l.effect(pol, [folds(ps, 0)] if pol != "TP0" else [np.zeros(len(ps), int)], w) if l.seq.any() else {n: 0.0}
                rec[pol + tag] = np.nan if e is None else e[n]
        if r < CFG["engine_check"]["cohorts"]:
            t = [Case.for_link(p, s, "S1", "M3").run(s)[0].first(s.target) for p in ps]
            worst = max(worst, abs(100 * (np.mean([met(v, h) for v in t]) - np.mean([met(v, h) for v in obs])) - rec["TP0"]))
        rows.append(rec)
    return rows, worst


if __name__ == "__main__":
    specs = [s for s in phase2_input.eligible_specs(phase2_input.load(sys.argv[1])) if s.operator == "release_dependency"]
    d = new_run("e7_links", {**CFG, "artifact": sys.argv[1], "worlds": KINDS}, uses_log=False)
    with Pool(2) as pool:
        res = pool.map(work, [(s, k, kind) for s in specs for k, kind in enumerate(KINDS)], chunksize=1)
    R = pd.DataFrame([r for a, _ in res for r in a]); R.to_csv(d / "replications.csv", index=False)
    S = R.drop(columns="cohort").groupby(["candidate", "kind"], sort=False).mean().reset_index(); S.to_csv(d / "summary.csv", index=False)
    old = pd.read_csv(ROOT / "runs/e7_synthetic_20261215T211056Z_104f184_186844b4/summary.csv").set_index("kind")
    m = S[S.candidate == "parallelism[LacticAcid -> IV Antibiotics]"].set_index("kind")
    c = {"engine_minus_closed_form_max": max(w for _, w in res), "stored_E7_TP0_max_diff": float((m["TP0 (condition off)"] - old.TP0).abs().max()), "stored_E7_truth_max_diff": float((m.true_effect - old.true_effect).abs().max())}
    save(d, "checks.json", c); pd.set_option("display.width", 250); print(S.round(1).to_string(index=False)); print(c); print(d)
