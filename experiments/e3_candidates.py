"""E3 candidates, E4 partial attribution, E6 sensitivity, E8 held-out variant.

Structure M3. S0 and S1 always together. Every figure is conditional on its scenario
and timing policy. Validation status comes from the E2 run named in the manifest."""
import json, sys
# Historical record. It produced runs/e3_candidates_20261215T211429Z_4aedf54_799e077d with
# candidate definitions that lived in Phase III. Since 16 December 2026 candidates come
# only from Phase II. Use p3_eligible.py and p3_diagnostic.py. To repeat this script,
# check out commit 4b634ef.
raise SystemExit(__doc__ + "\nHistorical script: see the comment at its top.")

from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import wasserstein_distance, norm
from common import ROOT, load_patients, new_run, save
from src.phase3_des import candidates as C, metrics as M
from src.phase3_des.fidelity import folds
from src.phase3_des.runner import Case
from src.phase3_des.stats import Arrays, attain_weighted, bootstrap, censoring_aware, mc_interval, percentile, simultaneous
from src.phase3_des.timing import DonorPool, direct_donor_lag, gated_lag, is_lactate_first, ungated_start

REPS = {"TP0": 1, "TP1": 200, "TP2": 10}
CFG = {"variant": "M3", "replications": REPS, "folds": 5, "split_repeats": 10, "bootstrap": 2000,
       "e2_run": sorted(p.name for p in (ROOT / "runs").glob("e2_*"))[-1], "contract_version": C.CONTRACT_VERSION}
KEYS = ("att_1h_R", "att_3h_R", "att_1h_S", "att_3h_S", "fluid_3h_R", "lactate_recorded", "lactate_recorded_primary", "lactate_3h_S")


def replicate(job):
    sc, cand, pol, reps = job
    P = load_patients(); ps = [Case(p, sc, "M3") for p in P]; out, keep = [], None
    base = [M.row(c.p, c.run()[0]) for c in ps]
    for r in reps:
        pools = None
        if pol != "TP0" and sc == "S1":
            lab = folds(P, r % 10)
            pools = [DonorPool([p for p, l in zip(P, lab) if l != f]) for f in range(5)]
        rows, br = [], 0
        for i, c in enumerate(ps):
            if not c.plan(cand)[0].affected:
                rows.append(base[i]); continue
            tr, _, b = c.run(cand, pol, pools[lab[i]] if pools else None, r)
            rows.append(M.row(c.p, tr)); br += len(b["introduced"])
        s = M.summarise(rows); pr = [(b["tta_r"] * 60, x["tta_r"] * 60) for b, x in zip(base, rows) if b["primary"]]
        a, b_ = np.array(pr).T; comp = M.wni_components(rows)
        out.append({"scenario": sc, "candidate": cand, "policy": pol, "rep": r,
                    **{k: s[k]["pct"] for k in KEYS}, **{k + "_num": s[k]["num"] for k in KEYS}, **{k + "_den": s[k]["den"] for k in KEYS},
                    "tta_median": s["tta_r"]["median"], "tta_mean": s["tta_r"]["mean"],
                    "cycle_median": s["cycle_primary"]["median"], "cycle_mean": s["cycle_primary"]["mean"],
                    "improved": int((b_ < a - 1).sum()), "worsened": int((b_ > a + 1).sum()), "unchanged": int((abs(b_ - a) <= 1).sum()),
                    "cross_1h_into": int(((a > 60 + 1e-6) & (b_ <= 60 + 1e-6)).sum()), "cross_1h_out": int(((a <= 60 + 1e-6) & (b_ > 60 + 1e-6)).sum()),
                    "introduced_breaches": br, "wni": M.wni(comp), "wni_n": comp["n"], **{"miss_" + k: v for k, v in comp["missed"].items()}})
        if r == 0:
            keep = [{"scenario": sc, "candidate": cand, "policy": pol, **x} for x in rows]
    return out, keep


def main():
    d = new_run("e3_candidates", CFG); P = load_patients(); arr = Arrays(P); n = len(arr.p)
    jobs = [(sc, "N0", "TP0", [0]) for sc in ("S0", "S1")]
    for c in C.CANDIDATES:
        jobs.append(("S0", c, "TP0", [0]))          # no gate, so no policy applies
        for pol, k in REPS.items():
            for q in range(0, k, 50):
                jobs.append(("S1", c, pol, list(range(q, min(q + 50, k)))))
    with Pool(2) as pool:
        res = pool.map(replicate, jobs, chunksize=1)
    R = pd.DataFrame([x for a, _ in res for x in a]).sort_values(["scenario", "candidate", "policy", "rep"])
    R.to_csv(d / "replications.csv", index=False)
    pd.DataFrame([x for _, k in res if k for x in k]).to_csv(d / "patients.csv.gz", index=False)
    b0 = R[(R.candidate == "N0") & (R.scenario == "S1")].iloc[0]; S = []
    num = [c for c in R.columns if c not in ("scenario", "candidate", "policy", "rep")]
    for (sc, c, pol), g in R.groupby(["scenario", "candidate", "policy"]):
        rec = {"scenario": sc, "candidate": c, "policy": pol, "replications": len(g)}
        for k in num:
            rec[k] = g[k].mean()
        for k in ("att_1h_R", "att_3h_R", "att_1h_S", "att_3h_S"):
            i = mc_interval(g[k] - b0[k]); rec["d_" + k] = i["mean"]
            rec["d_" + k + "_mc_lo"], rec["d_" + k + "_mc_hi"] = i["mc95"] or (None, None)
        rec["wni_change_pct"] = 100 * (rec["wni"] - b0.wni) / b0.wni
        S.append(rec)
    S = pd.DataFrame(S)
    z = S[S.scenario == "S0"]                  # contract: no gate, no change
    assert (z[["d_att_1h_R", "d_att_3h_R", "improved", "worsened"]].abs() < 1e-9).all().all(), "S0 must not move antibiotics"
    S.to_csv(d / "summary.csv", index=False)

    # Patient and donor uncertainty; closed form checked against the engine.
    specs = {f"{c}|{p}|{h}h|{o}": (c, p, h, o) for c in C.CANDIDATES for p in REPS for h in (1, 3) for o in "RS"}
    pt, D = bootstrap(arr, specs, CFG["bootstrap"]); boot, check = [], []
    for k, (c, p, h, o) in specs.items():
        e = S[(S.scenario == "S1") & (S.candidate == c) & (S.policy == p)].iloc[0][f"d_att_{h}h_{o}"]
        check.append({"contrast": k, "engine_cross_fitted": e, "closed_form_leave_self_out": pt[k], "gap": e - pt[k]})
        boot.append({"contrast": k + " vs baseline", "difference": pt[k], "lo": percentile(D[k])[0], "hi": percentile(D[k])[1]})
    for p in REPS:
        for h in (1, 3):
            a, b = f"C1|{p}|{h}h|R", f"C3|{p}|{h}h|R"
            boot.append({"contrast": f"C1 minus C3|{p}|{h}h|R", "difference": pt[a] - pt[b], "lo": percentile(D[a] - D[b])[0], "hi": percentile(D[a] - D[b])[1]})
    worst = max(check, key=lambda x: abs(x["gap"]) if "|TP0|" in x["contrast"] else 0)
    assert abs(worst["gap"]) < 1e-6, f"engine and closed form disagree under TP0: {worst}"
    pd.DataFrame(boot).to_csv(d / "paired_differences.csv", index=False); pd.DataFrame(check).to_csv(d / "engine_vs_closed_form.csv", index=False)
    sim = {}
    for p in REPS:
        a, b = f"C1|{p}|1h|R", f"C3|{p}|1h|R"
        sim[p] = simultaneous({"C1=C2=C4 vs baseline": pt[a], "C3 vs baseline": pt[b], "C1=C2=C4 vs C3": pt[a] - pt[b], "C1 vs C2": 0.0, "C1 vs C4": 0.0, "C2 vs C4": 0.0},
                              {"C1=C2=C4 vs baseline": D[a], "C3 vs baseline": D[b], "C1=C2=C4 vs C3": D[a] - D[b], **{k: 0 * D[a] for k in ("C1 vs C2", "C1 vs C4", "C2 vs C4")}})
    save(d, "simultaneous.json", sim)

    # E4
    idx = np.arange(n); base = 100 * arr.attain(idx, "N0", None, 1).mean()
    grid = [{"theta": round(t, 2), "att_1h_R": 100 * arr.attain(idx, "C1", "TP3", 1, theta=t).mean(), "att_3h_R": 100 * arr.attain(idx, "C1", "TP3", 3, theta=t).mean()} for t in np.arange(0, 1.0001, .05)]
    fine = np.arange(0, 1.0001, .001); fv = np.array([100 * arr.attain(idx, "C1", "TP3", 1, theta=t).mean() for t in fine])
    tip = {str(x): (float(fine[np.argmax(fv >= x)]) if (fv >= x).any() else None) for x in (40, 50, 60, 70, 80, 80.4)}
    gate_share = [(max(p.first("S"), p.first("L")) - p.first("S")) / (p.first("A") - p.first("S")) for p in arr.p if is_lactate_first(p) and p.first("A") > p.first("S")]
    save(d, "e4_partial_attribution.json", {"baseline": base, "grid": grid, "theta_needed_for_1h_attainment": tip,
         "recorded_share_of_S_to_A_before_lactate": {"median": float(np.median(gate_share)), "mean": float(np.mean(gate_share)), "p90": float(np.quantile(gate_share, .9))}})

    # E6
    pc = lambda **k: {p: 100 * float(arr.attain(idx, "C1", p, 1, **k).mean()) for p in REPS}
    all_lag = np.sort([p.first("A") - ungated_start(p) for p in arr.p if not is_lactate_first(p)])
    don = np.sort(arr.donor[~np.isnan(arr.donor)])
    w = lambda x: np.sort(np.minimum(x, np.quantile(x, .99)))
    pos = don[don > 1 / 60]; z = 1 - len(pos) / len(don); mu, sg = np.log(pos).mean(), np.log(pos).std(ddof=1); u = (np.arange(4000) + .5) / 4000
    logn = np.where(u <= z, 0.0, np.exp(mu + sg * norm.ppf(np.clip((u - z) / (1 - z), 1e-9, 1 - 1e-9))))
    ts, ws, surv, risk1 = censoring_aware(arr)
    km = lambda h: 100 * float(attain_weighted(arr, idx, "C1", h, ts, ws).mean())
    brng = np.random.default_rng(20261215); kb = []
    for _ in range(CFG["bootstrap"]):
        j = brng.integers(n, size=n); t_, w_, _m, _r = censoring_aware(arr, j)
        kb.append(100 * (attain_weighted(arr, j, "C1", 1, t_, w_) - arr.attain(j, "N0", None, 1)).mean())
    hyp = np.array([p.attrs["Hypotensie"] is False for p in arr.p]); late = np.array([p.first("A") - p.first("S") <= 24 for p in arr.p])
    sub = lambda m: {"n": int(m.sum()), "baseline": 100 * float(arr.attain(idx[m], "N0", None, 1).mean()), **{p: 100 * float(arr.attain(idx[m], "C1", p, 1, donors=don).mean()) for p in REPS}}
    e6 = {"baseline": base, "primary": pc(), "overhead_minutes": {m: pc(overhead=m / 60) for m in (5, 15, 30)},
          "donor_definition": {"directly_after_sepsis_triage": {"n": len(don), **pc()},
                               "all_not_lactate_first": {"n": len(all_lag), **pc(donors=all_lag)},
                               "no_gate_consistency_check": {"note": "Correct only if lactate does NOT gate antibiotics; E7 shows it fails when a gate is real. It is a check of whether the fast donors are explained by how donors are selected. It is not an effect estimate.", "events": len(ts), "still_followed_at_1h": int(risk1), "mass_never_observed_scored_as_missed": float(surv), "1h": km(1), "3h": km(3),
                                                       "difference_from_baseline_1h": km(1) - base, "difference_ci95": percentile(kb),
                                                       "within_1h_of_triage": float(ws[ts <= 1].sum()), "naive_within_1h": float(np.mean(don <= 1))}},
          "lag_shape": {"winsorised_99": pc(donors=w(don)), "zero_inflated_lognormal": pc(donors=logn)},
          "subgroups": {"no_recorded_hypotension": sub(hyp), "antibiotics_within_24h": sub(late)}}
    full = load_patients(window=False); fa = Arrays(full); fi = np.arange(len(fa.p))
    e6["window_including_post_admission"] = {"n": len(fi), "baseline": 100 * float(fa.attain(fi, "N0", None, 1).mean()), **{p: 100 * float(fa.attain(fi, "C1", p, 1).mean()) for p in REPS}}
    k2 = lambda p, add, den: 100 * (arr.attain(idx, "C1" if p else "N0", p, 1).sum() + add) / den
    e6["two_pre_registration_cases"] = {"excluded_809": {"baseline": k2(None, 0, 809), **{p: k2(p, 0, 809) for p in REPS}},
                                        "scored_met_811": {"baseline": k2(None, 2, 811), **{p: k2(p, 2, 811) for p in REPS}},
                                        "scored_missed_811": {"baseline": k2(None, 0, 811), **{p: k2(p, 0, 811) for p in REPS}}}
    fl = {}
    for bund in (False, True):
        rr = [M.row(p, Case(p, "S1", "M3", bund).run("C1", "TP0")[0]) for p in P]; s = M.summarise(rr)
        fl["fluids_move_with_antibiotics" if bund else "fluids_stay"] = {"fluid_3h": s["fluid_3h_R"], "cycle_mean_primary": s["cycle_primary"]["mean"], "att_1h": s["att_1h_R"]}
    e6["co_recorded_fluids_TP0"] = fl
    wg = []
    for lw in (0, .25, .5, .75, 1.0):
        ww = {"antibiotics_1h": 1.0, "fluids_3h": .5, "lactate_recorded": lw, "screening": 1.0}
        val = lambda g: sum(ww[k] * g["miss_" + k].mean() / g["wni_n"].mean() for k in ww)
        b = val(R[(R.candidate == "N0") & (R.scenario == "S1")])
        for (sc, c, pol), g in R[R.candidate != "N0"].groupby(["scenario", "candidate", "policy"]):
            wg.append({"lactate_weight": lw, "scenario": sc, "candidate": c, "policy": pol, "wni_change_pct": 100 * (val(g) - b) / b})
    pd.DataFrame(wg).to_csv(d / "wni_weight_grid.csv", index=False); save(d, "e6_sensitivity.json", e6)

    # E8: fit without any antibiotics-first patient, predict S->A of that group.
    af = [p for p in arr.p if p.first("L") is not None and p.first("A") < p.first("L")]
    rest = [p for p in arr.p if p not in af]; obs = np.array([p.first("A") - ungated_start(p) for p in af])
    own = np.array([gated_lag(p) for p in rest if is_lactate_first(p)]); dr = [direct_donor_lag(p) for p in rest if direct_donor_lag(p) is not None]
    desc = lambda v: {"n": len(v), "median_min": 60 * float(np.median(v)), "within_1h_pct": 100 * float(np.mean(v <= 1 + 1e-9)), "within_3h_pct": 100 * float(np.mean(v <= 3 + 1e-9))}
    save(d, "e8_heldout_variant.json", {"observed_antibiotics_first": desc(obs),
         "TP0_prediction_own_lag_after_lactate": {**desc(own), "emd_h": float(wasserstein_distance(own, obs))},
         "TP1_TP2": f"not possible: {len(dr)} donors remain once the group is held out, 30 required" if len(dr) < 30 else {**desc(np.array(dr)), "emd_h": float(wasserstein_distance(dr, obs))},
         "unchanged_process_lag": {**desc(np.array([p.first('A') - ungated_start(p) for p in rest if is_lactate_first(p)]))},
         "warning": "The group is defined by antibiotics coming before lactate, so short lags are over-represented. Agreement or disagreement is not causal evidence."})
    cols = ["scenario", "candidate", "policy", "att_1h_R", "d_att_1h_R", "att_3h_R", "att_1h_S", "att_3h_S", "lactate_recorded_primary", "lactate_3h_S", "cycle_mean", "improved", "worsened", "introduced_breaches", "wni_change_pct"]
    pd.set_option("display.width", 250, "display.max_columns", 30); print(S[cols].round(2).to_string(index=False))
    print(pd.DataFrame(boot).round(2).to_string(index=False)); print("max |engine-closed form|", pd.DataFrame(check).gap.abs().max()); print(d)


if __name__ == "__main__":
    main()
