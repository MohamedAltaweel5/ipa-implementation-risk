"""Exact look at what the submitted method draws from, on the real log (findings F-13, F-18)."""
import numpy as np
from common import new_run, save
from src.prep.load import load_event_log
from src.prep.scope import scope_er_core
from src.phase3_simulation.evaluate import ABX, LAC, build_eval_model
d = new_run("e5b_legacy_anchors", {}); m = build_eval_model(scope_er_core(load_event_log())); S = "ER Sepsis Triage"
n, fall, before, pat, use = 0, 0, 0.0, 0, {}
for acts, t, _ in m["cases"]:
    if ABX not in acts or LAC not in acts or t[acts.index(LAC)] >= t[acts.index(ABX)]:
        continue
    n += 1; k = acts.index(LAC) - 1
    if k < 0:
        use["none (first event)"] = use.get("none (first event)", 0) + 1; continue
    a = acts[k]; own = a in m["abx_arrival"]; pool = m["abx_arrival"].get(a, m["global_abx_pool"]); fall += not own
    use[a + ("" if own else " (fallback: every transition)")] = use.get(a + ("" if own else " (fallback: every transition)"), 0) + 1
    if S in acts:
        x = np.minimum(t[k] + pool, t[acts.index(ABX)]); p = float(np.mean(x < t[acts.index(S)] - 1)); before += p; pat += p > 0
out = {"affected": n, "anchor_before_lactate": use, "pool_sizes": {k: len(v) for k, v in m["abx_arrival"].items()}, "fallback_pool": len(m["global_abx_pool"]),
       "expected_patients_with_antibiotics_before_sepsis_triage": before, "patients_where_this_can_happen": pat}
save(d, "anchors.json", out); print(out)
