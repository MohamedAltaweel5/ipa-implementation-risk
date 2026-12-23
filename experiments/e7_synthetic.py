"""E7: can the method be fooled? Synthetic cohorts with a known answer."""
import numpy as np, pandas as pd
from common import new_run
from src.phase3_des.stats import Arrays, attain_weighted, censoring_aware, mc_interval
from src.phase3_des.candidates import Spec
from synthetic.generator import KINDS, make

RELEASE = Spec("synthetic:release", "release", "release_dependency", "LacticAcid", "IV Antibiotics")

CFG = {"patients": 1500, "cohorts": 60, "target_h": 1}


def main():
    d = new_run("e7_synthetic", CFG, uses_log=False); rows = []
    for k, kind in enumerate(KINDS):
        for r in range(CFG["cohorts"]):
            ps, truth = make(kind, CFG["patients"], np.random.default_rng([20261215, k, r]))
            a = Arrays(ps); i = np.arange(len(a.p)); b = a.attain(i, None, None, 1).mean()
            rec = {"scenario": KINDS[kind], "kind": kind, "cohort": r, "observed": 100 * b, "true_effect": 100 * (np.mean(truth <= 1) - b)}
            if (~np.isnan(a.donor)).sum() >= 30:
                for p in ("TP1", "TP2"):
                    rec[p] = 100 * (a.attain(i, RELEASE, p, 1).mean() - b)
                t, w, _, _ = censoring_aware(a); rec["TP1_censoring_aware"] = 100 * (attain_weighted(a, i, RELEASE, 1, t, w).mean() - b)
            rec["TP0"] = 100 * (a.attain(i, RELEASE, "TP0", 1).mean() - b); rows.append(rec)
    R = pd.DataFrame(rows); R.to_csv(d / "replications.csv", index=False); out = []
    for kind, g in R.groupby("kind", sort=False):
        o = {"scenario": KINDS[kind], "kind": kind, "true_effect": g.true_effect.mean()}
        for p in ("TP0", "TP1", "TP2", "TP1_censoring_aware"):
            if g[p].notna().all():
                m = mc_interval(g[p] - g.true_effect); o[p] = g[p].mean(); o[p + "_error"] = m["mean"]
                o[p + "_error_mc95"] = m["mc95"] and [round(x, 2) for x in m["mc95"]]
        out.append(o)
    S = pd.DataFrame(out); S.to_csv(d / "summary.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30); print(S.round(2).to_string(index=False)); print(d)


if __name__ == "__main__":
    main()
