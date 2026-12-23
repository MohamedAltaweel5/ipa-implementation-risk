"""E5: the published method with and without its one-sided cap; same random numbers.
Also gives replication-level intervals."""
import json
import numpy as np, pandas as pd
from scipy.stats import t as tdist
from common import ROOT, new_run, save
from src.prep.load import load_event_log
from src.prep.scope import scope_er_core
from src.phase3_simulation.evaluate import build_eval_model
from src.legacy_comparison.uncapped import exact, replicate

IDS = {"C1": "C1_resequence_abx_before_lactate", "C2": "C2_parallel_lactate_antibiotics",
       "C3": "C3_triage_infection_expedite", "C4": "C4_eliminate_lactate_from_path"}
cfg = {"n": 1000, "replications": 20, "seeds": "500-519 (published)"}
d = new_run("e5_legacy_cap", cfg)
m = build_eval_model(scope_er_core(load_event_log()))
pub = {c["candidate_id"]: c for c in json.loads((ROOT / "outputs/results.json").read_text())["phase3"]["stage2_evaluation"]["candidates"]}
R = pd.DataFrame([{"candidate": k, "cap": cap, "rep": r, **replicate(m, v, 1000, 500 + r, cap)}
                  for k, v in IDS.items() for cap in (True, False) for r in range(20)])
R.to_csv(d / "replications.csv", index=False)


def mc(x):
    x = np.asarray(x, float); h = tdist.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return {"mean": x.mean(), "mc95": [x.mean() - h, x.mean() + h]}


out = {"reproduces_published": {}, "by_candidate": {}, "exact": {}}
for k, v in IDS.items():
    a, b = (R[(R.candidate == k) & (R.cap == c)].set_index("rep") for c in (True, False))
    out["reproduces_published"][k] = {"here": round(a.cand_1h.mean(), 3), "published": pub[v]["predicted_compliance_1h"]}
    assert out["reproduces_published"][k]["here"] == pub[v]["predicted_compliance_1h"]
    out["by_candidate"][k] = {q: {"capped": mc(a[q]), "uncapped": mc(b[q]), "uncapped_minus_capped": mc(b[q] - a[q])}
                              for q in ("cand_1h", "cand_3h", "cand_median", "cand_mean", "improved", "worsened")}
    out["by_candidate"][k]["capped_minus_baseline_1h"] = mc(a.cand_1h - a.base_1h)
    out["by_candidate"][k]["uncapped_minus_baseline_1h"] = mc(b.cand_1h - b.base_1h)
    out["exact"][k] = {"capped": exact(m, v, True), "uncapped": exact(m, v, False),
                       "capped_3h": exact(m, v, True, 3.0)["pct"], "uncapped_3h": exact(m, v, False, 3.0)["pct"]}
p = R[R.cap].pivot(index="rep", columns="candidate", values="cand_1h")
out["published_C1_minus_C3"] = {**mc(p.C1 - p.C3), "replications_where_C3_higher": int((p.C3 > p.C1).sum()),
                                "exact": out["exact"]["C1"]["capped"]["pct"] - out["exact"]["C3"]["capped"]["pct"]}
save(d, "summary.json", out)
print(json.dumps(out, default=float, indent=0)[:6000]); print(d)
