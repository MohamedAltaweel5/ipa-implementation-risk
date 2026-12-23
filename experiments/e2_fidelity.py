"""E2: baseline fidelity, noise floor and three negative controls. All folds are kept."""
from multiprocessing import Pool
import sys
import numpy as np, pandas as pd
from common import load_patients, new_run, save
from src.phase3_des import fidelity as Fi
from src.phase3_des.runner import Case

CFG = {"folds": 5, "repeats": 10, "replications": 20, "noise_draws": 200,
       "structures": [["S0", "M1"], ["S0", "M2"], ["S1", "M1"], ["S1", "M2"]],
       "controls": list(Fi.CONTROLS), "pass_share": Fi.PASS_SHARE, "attainment_limit_points": Fi.ATT_LIMIT}


def work(rep):
    P = load_patients()
    real = [Fi.describe(p, Case(p, "S0").run()[0]) for p in P]
    lab, rows, info = Fi.folds(P, rep), [], []
    for f in range(CFG["folds"]):
        tr, te = np.flatnonzero(lab != f), np.flatnonzero(lab == f)
        rng = lambda *k: np.random.default_rng(np.random.SeedSequence(20261215, spawn_key=(10, rep, f, *k)))
        obs = Fi.features([real[i] for i in te])
        floor = Fi.noise_floor([real[i] for i in tr], len(te), rng(0), CFG["noise_draws"])
        for si, (sc, v) in enumerate(CFG["structures"]):
            m = Fi.SimulationModel([P[i] for i in tr], sc, v)
            info.append({"repeat": rep, "fold": f, "structure": f"{sc}/{v}", "model_hash": m.hash(),
                         "pool_sizes": m.sizes, "merged_pools": {str(k): n for k, n in m.merged.items()}})
            for ci, c in enumerate([None, *CFG["controls"]]):
                D, S = [], []
                for r in range(CFG["replications"]):
                    ft = Fi.features(m.simulate(len(te), rng(1, si, ci, r), c))
                    D.append(Fi.distance(ft, obs)); S.append({k: ft[k] for k in Fi.ATT})
                for k in D[0]:
                    rows.append({"repeat": rep, "fold": f, "n_test": len(te), "structure": f"{sc}/{v}",
                                 "control": c or "model", "metric": k, "distance": float(np.mean([d[k] for d in D])),
                                 "floor95": floor[k], "observed": float(obs[k]) if k in Fi.ATT else None,
                                 "simulated": float(np.mean([s[k] for s in S])) if k in Fi.ATT else None})
    return rows, info


if "--iteration2" in sys.argv:       # protocol, section 7
    CFG["structures"] = [["S0", "M3"], ["S1", "M3"]]
    CFG["iteration"] = 2

if __name__ == "__main__":
    d = new_run("e2_fidelity", CFG)
    with Pool(2) as pool:
        res = pool.map(work, range(CFG["repeats"]), chunksize=1)
    df = pd.DataFrame([r for a, _ in res for r in a])
    df.to_csv(d / "fidelity.csv", index=False)
    save(d, "models.json", [i for _, b in res for i in b])
    g = {f"{s}|{c}": Fi.gate(x.to_dict("records")) for (s, c), x in df.groupby(["structure", "control"])}
    save(d, "gate.json", g)
    for k, v in g.items():
        bad = [m for m, x in v["metrics"].items() if not x["pass"]]
        print(f"{k:36s} {'PASS' if v['passed'] else 'FAIL'}  failed: {', '.join(bad) or '-'}")
    print(d)
