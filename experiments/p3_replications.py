"""Monte Carlo variability of TP1 and TP2 for every link: one row per replication of p3_links.py.
Usage: python p3_replications.py <candidates.json> <p3_links run>"""
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import pandas as pd
import p3_links as L
from common import new_run, save
from src.phase3_des import phase2_input

L.load_patients = lru_cache(None)(L.load_patients)


def one(a):
    r = L.job(a)[4]
    return None if r is None else r[0]


if __name__ == "__main__":
    art = phase2_input.load(sys.argv[1]); run = Path(sys.argv[2])
    specs = [s for s in phase2_input.eligible_specs(art) if s.operator == "release_dependency" and not s.attribute]
    d = new_run("p3_replications", {"artifact": sys.argv[1], "links": run.name, "replications": L.REPS})
    jobs = [(s, "S1", pol, [r], 0) for s in specs for pol in ("TP1", "TP2") for r in range(L.REPS[pol])]
    with Pool(2) as pool:
        res = pool.map(one, jobs, chunksize=5)
    rows = [{"candidate": j[0].candidate_id, "policy": j[2], "replication": j[3][0], "target": k, "attainment_pct": 100 * m[f"{k}_after"] / m["cohort"]}
            for j, m in zip(jobs, res) if m is not None for k, _, _ in L.TARGETS[L.CODE[j[0].target]]]
    R = pd.DataFrame(rows); R.to_csv(d / "replications.csv.gz", index=False)
    g = R.groupby(["candidate", "policy", "target"]).attainment_pct
    S = pd.DataFrame({"replications": g.size(), "mean": g.mean(), "sd": g.std(), "min": g.min(), "max": g.max(), "p2_5": g.quantile(.025), "p97_5": g.quantile(.975)}).reset_index()
    T = pd.read_csv(run / "results.csv"); T = T[(T.scenario == "S1") & (T.added_delay_min == 0)]; bad = []
    for _, s in S.iterrows():
        t = T[(T.candidate == s.candidate) & (T.policy == s.policy) & (T.target == s.target)].iloc[0]
        if abs(100 * t.after / t.cohort - s["mean"]) > 1e-9: bad.append((s.candidate, s.policy, s.target))
    S.to_csv(d / "summary.csv", index=False); save(d, "checks.json", {"passed": not bad, "failures": bad}); print(S.round(2).to_string()); print("checks", bad or "passed"); print(d)
