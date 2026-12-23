"""E1: log identity, cohort accounting, replay identity. Then the lactate checks,
which must exist before any candidate result."""
import numpy as np, pandas as pd
from common import new_run, save
from src.phase3_des import dataset
from src.phase3_des.metrics import met, rate, row, summarise
from src.phase3_des.process import CODE, inherited_exceptions
from src.phase3_des.runner import Case
from src.phase3_des.timing import direct_donor_lag, gated_lag, is_lactate_first

C, ACT, TS = "case:concept:name", "concept:name", "time:timestamp"
rng = np.random.default_rng(20261215)
df = dataset.read_log()
P, FULL = dataset.patients(df), dataset.patients(df, window=False)
d = new_run("e1_cohort", {"bootstrap": 2000, "seed": 20261215})
full = {p.cid: p for p in FULL}


def ci(f, *arrs, b=2000):
    n = [len(a) for a in arrs]
    v = [f(*[a[rng.integers(k, size=k)] for a, k in zip(arrs, n)]) for _ in range(b)]
    return [float(np.quantile(v, q)) for q in (.025, .975)]


def smd(x, y):
    x, y = np.array([v for v in x if v is not None], float), np.array([v for v in y if v is not None], float)
    s = np.sqrt((x.var() + y.var()) / 2)
    return float((x.mean() - y.mean()) / s) if s else 0.0


# --- E1: identity and cohort -------------------------------------------------
err, n_ev, rows = 0.0, 0, []
for p in P:
    c = Case(p, "S1", "M3"); tr, _, b = c.run()
    assert not b["introduced"] and len(tr.visible()) == len(p.events)
    err = max([err] + [abs(e.event_time - c.t[e.name]) * 3600 for e in tr.visible()]); n_ev += len(p.events)
    rows.append(row(p, tr))
pd.DataFrame(rows).to_csv(d / "patients.csv.gz", index=False)
noA = [p for p in FULL if p.first("A") is None]
post = [p for p in P if p.first("A") is None and full[p.cid].first("A") is not None]
pre = [p for p in FULL if p.first("A") is not None and p.first("A") < 0]
treated = [p for p in FULL if p.first("A") is not None]
disp = df.groupby(C)[ACT].agg(set)
prof = lambda ps: {
    "n": len(ps), **{f: rate([p.attrs[f] for p in ps]) for f in dataset.FLAGS},
    "age_mean": float(np.mean([p.attrs["Age"] for p in ps if p.attrs["Age"] is not None])),
    "age_missing": sum(p.attrs["Age"] is None for p in ps),
    "lactate_recorded": rate([p.first("L") is not None for p in ps]),
    "fluid_recorded": rate([p.first("F") is not None for p in ps]),
    "lactate_gt2": rate([None if p.attrs["lactate_value"] is None else p.attrs["lactate_value"] > 2 for p in ps]),
    "admitted_ward": rate(["Admission NC" in disp[p.cid] for p in ps]),
    "admitted_icu": rate(["Admission IC" in disp[p.cid] for p in ps]),
    "any_release": rate([any(a.startswith("Release") for a in disp[p.cid]) for p in ps]),
    "events_median": float(np.median([len(df[df[C] == p.cid]) for p in ps]))}
ttaF = np.array([p.first("A") for p in treated])
base = summarise(rows)
m1 = lambda ok, n: {"num": int(ok), "den": int(n), "pct": 100 * ok / n}
cohort = {
    "log": {"sha256": dataset.LOG_SHA256, "cases": int(df[C].nunique()), "events": len(df),
            "activities": df[ACT].value_counts().to_dict(),
            "duplicate_case_activity_time_rows": int(df.duplicated([C, ACT, TS]).sum()),
            "events_sharing_a_timestamp": int((df.groupby([C, TS])[ACT].transform("size") > 1).sum()),
            "missing_flags": {f: int(sum(p.attrs[f] is None for p in P)) for f in dataset.FLAGS},
            "missing_age": sum(p.attrs["Age"] is None for p in P)},
    "replay": {"patients": len(P), "events": n_ev, "max_error_seconds": err},
    "flow": {"cases": len(P), "no_antibiotic_event": len(noA), "antibiotics_only_after_admission": [p.cid for p in post],
             "antibiotics_before_registration": [p.cid for p in pre], "in_window": sum(p.first("A") is not None for p in P),
             "primary_cohort": sum(r["primary"] for r in rows),
             "registration_not_first_in_window": sum(p.events[0].code != "R" for p in P),
             "registration_not_first_any_activity": int((df.groupby(C)[TS].min() < df[df[ACT] == "ER Registration"].set_index(C)[TS]).sum()),
             "inherited_exceptions": pd.Series([x for p in P for x in inherited_exceptions(p)]).value_counts().to_dict()},
    "baseline_primary": base,
    "legacy_definition": {"1h": m1(sum(met(x, 1) for x in ttaF), len(ttaF)), "3h": m1(sum(met(x, 3) for x in ttaF), len(ttaF)),
                          "median_h": float(np.median(ttaF)), "note": "823 cases; counts two negative intervals as met"},
    "missing_record_scenarios_1h": {
        "excluded": base["att_1h_R"],
        "all_missing_scored_missed": m1(sum(met(x, 1) for x in ttaF), 1050),
        "all_missing_scored_met": m1(sum(met(x, 1) for x in ttaF) + len(noA), 1050),
        "note": "assumptions about missing records; not confidence intervals"},
    "no_antibiotic_profile": prof(noA), "antibiotic_profile": prof(treated)}
save(d, "cohort.json", cohort)

# --- 6.2 Lactate checks ------------------------------------------------------
lab = df[df[ACT].isin(["LacticAcid", "CRP", "Leucocytes"])]
fl = lab[lab[ACT] == "LacticAcid"].groupby(C)[TS].min()
same = {o: float(np.mean([t in set(g) for t, g in ((fl[c], lab[(lab[ACT] == o) & (lab[C] == c)][TS]) for c in fl.index)]))
        for o in ("CRP", "Leucocytes")}


def hazard(outcome, cov_codes, start="S", horizon=24.0, keep=lambda p: True):
    """Cox partial likelihood, time from sepsis triage, time-varying indicators
    'lactate recorded'. Split by time since lactate. Newton iterations."""
    T, E, X = [], [], []
    for p in P:
        s = p.first(start)
        if s is None or not keep(p):
            continue
        o, l = p.first(outcome), p.first("L")
        if o is not None and o < s:
            continue
        end = min(o - s if o is not None else horizon, horizon)
        T.append(end); E.append(o is not None and o - s <= horizon); X.append(np.inf if l is None else l - s)
    T, E, X = np.array(T), np.array(E), np.array(X)
    z = cov_codes
    def cov(at):
        since = at - X
        return np.stack([((since > lo) & (since <= hi)).astype(float) for lo, hi in z], 1)
    ev = np.sort(np.unique(T[E])); beta = np.zeros(len(z))
    for _ in range(30):
        g, H = np.zeros(len(z)), np.zeros((len(z),) * 2)
        for t in ev:
            risk = T >= t; Z = cov(t); w = np.exp(Z @ beta) * risk
            dd = (T == t) & E; s0 = w.sum(); m = (w[:, None] * Z).sum(0) / s0
            V = (w[:, None, None] * Z[:, :, None] * Z[:, None, :]).sum(0) / s0 - np.outer(m, m)
            g += Z[dd].sum(0) - dd.sum() * m; H += dd.sum() * V
        step = np.linalg.solve(H, g); beta += step
        if abs(step).max() < 1e-8:
            break
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return {"n": len(T), "events": int(E.sum()),
            "hazard_ratio": [{"hours_since_lactate": f"{lo}-{hi}", "hr": float(np.exp(b)),
                              "ci95": [float(np.exp(b - 1.96 * x)), float(np.exp(b + 1.96 * x))]}
                             for (lo, hi), b, x in zip(z, beta, se)]}


susp = lambda p: p.attrs["InfectionSuspected"] is True
bands = [(0, .5), (.5, 1), (1, 2), (2, np.inf)]
prim = [p for p in P if is_lactate_first(p) and p.first("A") >= 0]
val = [(p.attrs["lactate_value"], gated_lag(p) * 60) for p in prim if p.attrs["lactate_value"] is not None]
lo, hi = (np.array([x for v, x in val if v <= 2]), np.array([x for v, x in val if v > 2]))
vv = np.array(val)
from scipy.stats import spearmanr
flu = [(p.attrs["lactate_value"], (p.first("F") - max(p.first("S"), p.first("L"))) * 60) for p in P
       if p.first("F") is not None and p.first("L") is not None and p.first("S") is not None and p.first("L") < p.first("F")
       and p.attrs["lactate_value"] is not None and p.first("F") >= p.first("S")]
fv = np.array(flu)
af = [p for p in P if p.first("A") is not None and p.first("L") is not None and p.first("A") < p.first("L")]
keys = [*dataset.FLAGS, "Age", "lactate_value"]
sh = lambda f, ps: float(np.median([f(p) * 60 for p in ps]))
donors = [p for p in P if direct_donor_lag(p) is not None]
out = {
    "timestamp_meaning": {"first_lactate_same_stamp_as": same, "n": len(fl),
        "whole_minute_share": float((lab[TS].dt.second == 0).mean()),
        "reading": "Lactate, CRP and leucocytes share one timestamp. That fits a sample or order time, not three result times. Not proven."},
    "rate_check_antibiotics_any": hazard("A", [(0, np.inf)]), "rate_check_antibiotics": hazard("A", bands),
    "placebo_fluids_any": hazard("F", [(0, np.inf)]), "placebo_fluids": hazard("F", bands),
    # Patients without suspected infection rarely get lactate or antibiotics, which alone
    # would create an association. Suspicion is recorded at registration, so restricting
    # on it does not condition on the future.
    "suspected_only": {"antibiotics_any": hazard("A", [(0, np.inf)], keep=susp), "antibiotics": hazard("A", bands, keep=susp),
                       "fluids_any": hazard("F", [(0, np.inf)], keep=susp), "fluids": hazard("F", bands, keep=susp)},
    "counterexamples": {"antibiotics_first": len(af), "lactate_first": len(prim),
        "ties": sum(p.first("A") is not None and p.first("L") == p.first("A") for p in P),
        "smd_antibiotics_first_minus_lactate_first": {k: smd([p.attrs[k] for p in af], [p.attrs[k] for p in prim]) for k in keys}},
    "value_check": {"n": len(val), "gt2": len(hi), "le2": len(lo), "median_lag_min_gt2": float(np.median(hi)), "median_lag_min_le2": float(np.median(lo)),
        "difference_min": float(np.median(hi) - np.median(lo)), "difference_ci95": ci(lambda a, b: np.median(a) - np.median(b), hi, lo),
        "spearman": float(spearmanr(vv[:, 0], vv[:, 1])[0]), "spearman_p": float(spearmanr(vv[:, 0], vv[:, 1])[1]),
        "by_band": [{"band": f"{a}-{b}", "n": int(((vv[:, 0] > a) & (vv[:, 0] <= b)).sum()),
                     "median_lag_min": float(np.median(vv[(vv[:, 0] > a) & (vv[:, 0] <= b), 1]))} for a, b in ((0, 1), (1, 2), (2, 4), (4, 99))],
        "fluids_same_check": {"n": len(flu), "median_gt2": float(np.median(fv[fv[:, 0] > 2, 1])), "median_le2": float(np.median(fv[fv[:, 0] <= 2, 1]))}},
    "where_the_time_goes_lactate_first": {"n": len(prim),
        "S_to_gate_median_min": sh(lambda p: max(p.first("S"), p.first("L")) - p.first("S"), prim),
        "gate_to_A_median_min": sh(gated_lag, prim), "S_to_A_median_min": sh(lambda p: p.first("A") - p.first("S"), prim),
        "gate_share_of_total_S_to_A_time": float(sum(max(p.first("S"), p.first("L")) - p.first("S") for p in prim) / sum(p.first("A") - p.first("S") for p in prim)),
        "lactate_before_or_at_S": sum(p.first("L") <= p.first("S") for p in prim)},
    "donors": {"n": len(donors), "median_min": sh(direct_donor_lag, donors), "mean_min": float(np.mean([direct_donor_lag(p) * 60 for p in donors])),
        "smd_vs_lactate_first": {k: smd([p.attrs[k] for p in donors], [p.attrs[k] for p in prim]) for k in keys}}}
save(d, "dependency_checks.json", out)
import json
print(json.dumps(out["suspected_only"], default=float)); print(d)
