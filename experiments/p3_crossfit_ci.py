"""Cross-fitted point estimates and case-bootstrap intervals for TP1 and TP2.

A calculation, not a simulation. Validations run first; if any fails, the bootstrap is
not run and the failures are written to the run folder.
Usage: python p3_crossfit_ci.py <candidates.json> [B] [M]"""
import hashlib, json, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from common import ROOT, load_patients, new_run, save
from src.phase3_des import crossfit as X, phase2_input
from src.phase3_des.fidelity import folds
from src.phase3_des.timing import PoolTooSmall

ELIG = ROOT / "runs/p3_eligible_20261215T221442Z_e1cb4f9_0ffb353c"
DIAG = ROOT / "runs/p3_diagnostic_20261215T221510Z_e1cb4f9_7492d201"
E3 = ROOT / "runs/e3_candidates_20261215T211429Z_4aedf54_799e077d"
BOOT_ROOT = 20261218
ENGINE_SPLITS = 10            # p3_common.py line 22: folds(P, r % 10)
TOL_EXACT, TOL_Z = 1e-9, 3.0
KEYS = [k for k, _, _ in X.OUTCOMES]
_G = {}


def _init(art_path):
    P = load_patients(); art = phase2_input.load(art_path)
    _G.update(P=P, specs=phase2_input.eligible_specs(art) + phase2_input.diagnostic_specs(art, ["C1", "C3", "C4"]))


def one_draw(job):
    b, m = job; P, specs = _G["P"], _G["specs"]
    rng = np.random.default_rng(np.random.SeedSequence(BOOT_ROOT, spawn_key=(b,)))
    cases, uniq = X.resample(P, rng)
    splits = X.draw_splits(P, uniq, cases, m, BOOT_ROOT, b)
    try:
        res, base, _, coh = X.evaluate(cases, splits, specs)
        chk = X.check_copies(cases, splits)
    except PoolTooSmall as e:
        return {"draw": b, "ok": False, "reason": str(e)}
    row = {"draw": b, "ok": True, "reason": "", "n_cases": len(cases), "n_unique": len(uniq), "n_cohort": len(coh.p), **chk}
    for (c, pol, k), v in res.items():
        row[f"{c}|{pol}|{k}"] = v.mean() - base[k]
    return row


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    art_path = sys.argv[1]; B = int(sys.argv[2]) if len(sys.argv) > 2 else 2000; M = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    art = phase2_input.load(art_path); P = load_patients()
    specs = phase2_input.eligible_specs(art) + phase2_input.diagnostic_specs(art, ["C1", "C3", "C4"])
    cfg = {"artifact": art_path, "artifact_sha256": art["content_sha256"], "B": B, "M": M, "bootstrap_seed_root": BOOT_ROOT,
           "engine_point_splits": f"folds(P, s) for s in 0..{ENGINE_SPLITS - 1}, seed 20261215, as p3_common.py",
           "resampling_unit": "case, all 1,050", "stored_runs": [ELIG.name, DIAG.name, E3.name],
           "candidates": {s.candidate_name: s.evaluation_class for s in specs}}
    d = new_run("p3_crossfit_ci", cfg); t0 = time.time()
    man = json.loads((d / "manifest.json").read_text())
    man["code_sha256"] = {p: sha(ROOT / p) for p in ("src/phase3_des/crossfit.py", "experiments/p3_crossfit_ci.py",
                                                     "src/phase3_des/timing.py", "src/phase3_des/fidelity.py", "src/phase3_des/candidates.py")}
    man["artifact_file_sha256"] = sha(ROOT / art_path)
    (d / "manifest.json").write_text(json.dumps(man, indent=1, default=str))

    # ---- point estimates on the engine's own splits --------------------------------------
    splits0 = [folds(P, s) for s in range(ENGINE_SPLITS)]
    res, base, probs, coh = X.evaluate(P, splits0, specs, ("TP0", "TP1", "TP2"))
    S = pd.concat([pd.read_csv(ELIG / "summary.csv"), pd.read_csv(DIAG / "summary.csv")])
    R = pd.concat([pd.read_csv(ELIG / "replications.csv"), pd.read_csv(DIAG / "replications.csv")])
    srow = lambda c, sc, pol: S[(S.candidate == c) & (S.scenario == sc) & (S.policy == pol)].iloc[0]
    V, fail = {}, []

    # V5 baseline
    b0 = srow("baseline", "S1", "TP0")
    V["V5_baseline"] = {k: {"calc": base[k], "stored": float(b0[k]), "diff": abs(base[k] - b0[k])} for k in KEYS}
    fail += [f"V5 {k}" for k in KEYS if V["V5_baseline"][k]["diff"] > TOL_EXACT]
    # V1 TP0
    V["V1_TP0"] = {}
    for s in specs:
        r = srow(s.candidate_name, "S1", "TP0")
        for k in KEYS:
            v = res[(s.candidate_name, "TP0", k)]
            dd = max(abs(v - r[k]))
            V["V1_TP0"][f"{s.candidate_name}|{k}"] = {"calc": float(v[0]), "stored": float(r[k]), "max_diff": dd}
            if dd > TOL_EXACT: fail.append(f"V1 {s.candidate_name} {k}")
    # V2 TP2 per split
    V["V2_TP2_per_split"] = {}
    for s in specs:
        g = R[(R.candidate == s.candidate_name) & (R.scenario == "S1") & (R.policy == "TP2")].sort_values("rep")
        for k in KEYS:
            v = res[(s.candidate_name, "TP2", k)]
            num = np.array([p.sum() for p in probs[(s.candidate_name, "TP2", k)]])
            dd = float(max(abs(v - g[k].values))); dn = float(max(abs(num - g[k + "_num"].values)))
            V["V2_TP2_per_split"][f"{s.candidate_name}|{k}"] = {"max_diff_pct": dd, "max_diff_numerator": dn, "splits": len(g)}
            if dd > TOL_EXACT or dn > TOL_EXACT or len(g) != ENGINE_SPLITS: fail.append(f"V2 {s.candidate_name} {k}")
    # V3 TP1 per split and V4 overall, against the exact Monte Carlo error of one uniform draw
    V["V3_TP1_per_split"], V["V4_TP1_overall"] = {}, {}
    for s in specs:
        g = R[(R.candidate == s.candidate_name) & (R.scenario == "S1") & (R.policy == "TP1")]
        for k in KEYS:
            pr = probs[(s.candidate_name, "TP1", k)]; n = len(pr[0]); zs = []
            var_split = [float((p * (1 - p)).sum()) for p in pr]
            for j in range(ENGINE_SPLITS):
                e = g[g.rep % ENGINE_SPLITS == j][k]; se = 100 * np.sqrt(var_split[j]) / n / np.sqrt(len(e))
                zs.append((res[(s.candidate_name, "TP1", k)][j] - e.mean()) / se)
            worst = float(max(np.abs(zs)))
            V["V3_TP1_per_split"][f"{s.candidate_name}|{k}"] = {"z": [round(z, 3) for z in zs], "max_abs_z": worst, "reps_per_split": int(len(g) / ENGINE_SPLITS)}
            if worst > TOL_Z: fail.append(f"V3 {s.candidate_name} {k} |z|={worst:.2f}")
            reps = len(g) / ENGINE_SPLITS
            se_all = 100 * np.sqrt(sum(reps * v for v in var_split)) / n / len(g)
            calc = float(res[(s.candidate_name, "TP1", k)].mean()); eng = float(g[k].mean())
            z = (calc - eng) / se_all
            V["V4_TP1_overall"][f"{s.candidate_name}|{k}"] = {"cross_fitted": calc, "engine_mean": eng, "diff": calc - eng, "mc_se": se_all, "z": z}
            if abs(z) > TOL_Z: fail.append(f"V4 {s.candidate_name} {k} |z|={abs(z):.2f}")
    # V6 earlier closed form (in-cohort donors, no folds)
    old = pd.concat([pd.read_csv(ELIG / "paired_differences.csv").assign(src="eligible"), pd.read_csv(E3 / "paired_differences.csv").assign(src="E3")])
    V["V6_old_closed_form"] = {}
    for s in specs:
        for pol in ("TP1", "TP2"):
            for k, t, o in X.OUTCOMES:
                h = int(t)
                key = f"{s.candidate_name}|{pol}|{h}h|{o}"
                hit = old[old.contrast.str.startswith(key + " vs baseline")]
                if hit.empty:
                    continue
                calc = 100 * (X.in_cohort_values(coh, s, pol, t, o) - X.baseline(coh, t, o)).mean()
                stored = float(hit.difference.iloc[0])
                V["V6_old_closed_form"][key] = {"calc": calc, "stored": stored, "source": hit.src.iloc[0], "diff": abs(calc - stored)}
                if abs(calc - stored) > TOL_EXACT: fail.append(f"V6 {key}")
    # V7 invariance on the point estimates
    inv = {f"{pol}|{k}": float(max(max(abs(res[("C1", pol, k)] - res[("C2", pol, k)])), max(abs(res[("C4", pol, k)] - res[("C2", pol, k)]))))
           for pol in ("TP0", "TP1", "TP2") for k in KEYS}
    V["V7_C1_C2_C4_point"] = inv; fail += [f"V7 {k}" for k, v in inv.items() if v > 0]

    point = {f"{c}|{pol}|{k}": float(v.mean() - base[k]) for (c, pol, k), v in res.items()}
    levels = {f"{c}|{pol}|{k}": float(v.mean()) for (c, pol, k), v in res.items()}
    save(d, "point_estimates.json", {"baseline": base, "difference": point, "level": levels,
                                     "per_split_level": {f"{c}|{pol}|{k}": list(map(float, v)) for (c, pol, k), v in res.items()}})
    if fail:
        save(d, "validation.json", {"passed": False, "failures": fail, "checks": V})
        print("VALIDATION FAILED; bootstrap not run:", fail); print(d); raise SystemExit(1)

    # ---- bootstrap -----------------------------------------------------------------------
    with Pool(2, initializer=_init, initargs=(art_path,)) as pool:
        rows = pool.map(one_draw, [(b, M) for b in range(B)], chunksize=10)
    D = pd.DataFrame(rows).sort_values("draw"); D.to_csv(d / "draws.csv.gz", index=False)
    ok = D[D.ok]; failed = D[~D.ok]
    # V8 copies and V7 on every draw
    V["V8_copies"] = {"draws_checked": int(len(ok)), "copies_split_across_folds": int(ok.copies_split_across_folds.sum()),
                      "draws_multiplicity_lost": int((~ok.multiplicity_kept.astype(bool)).sum()),
                      "draws_own_case_in_own_pool": int(ok.own_case_in_own_pool.astype(bool).sum())}
    if V["V8_copies"]["copies_split_across_folds"] or V["V8_copies"]["draws_multiplicity_lost"] or V["V8_copies"]["draws_own_case_in_own_pool"]:
        fail.append("V8 copies")
    cols = [c for c in D.columns if c.count("|") == 2]
    inv_b = {f"{pol}|{k}": float(max((ok[f"C1|{pol}|{k}"] - ok[f"C2|{pol}|{k}"]).abs().max(), (ok[f"C4|{pol}|{k}"] - ok[f"C2|{pol}|{k}"]).abs().max()))
             for pol in ("TP1", "TP2") for k in KEYS}
    V["V7_C1_C2_C4_draws"] = inv_b; fail += [f"V7 draws {k}" for k, v in inv_b.items() if v > 0]
    V["V9_failed_draws"] = {"failed": int(len(failed)), "reasons": failed.reason.value_counts().to_dict()}

    # ---- summary -------------------------------------------------------------------------
    eng = {}
    for c in ("C1", "C2", "C3", "C4"):
        for pol in ("TP1", "TP2"):
            r = srow(c, "S1", pol)
            for k in KEYS:
                eng[f"{c}|{pol}|{k}"] = float(r[k] - b0[k])
    out = []
    for c in cols:
        cand, pol, k = c.split("|"); x = ok[c].values
        h, o = k[4], k[-1]
        old_hit = old[old.contrast.str.startswith(f"{cand}|{pol}|{h}h|{o} vs baseline")]
        out.append({"candidate": cand, "class": cfg["candidates"][cand], "policy": pol, "outcome": k,
                    "baseline_pct": base[k], "level_pct": levels[c], "difference": point[c],
                    "lo95": float(np.percentile(x, 2.5)), "hi95": float(np.percentile(x, 97.5)), "boot_se": float(x.std(ddof=1)),
                    "boot_mean": float(x.mean()), "draws_ok": int(len(x)), "draws_failed": int(len(failed)),
                    "engine_replication_mean_difference": eng[c],
                    "old_closed_form_difference": float(old_hit.difference.iloc[0]) if len(old_hit) else None,
                    "old_lo95": float(old_hit.lo.iloc[0]) if len(old_hit) else None, "old_hi95": float(old_hit.hi.iloc[0]) if len(old_hit) else None})
    T = pd.DataFrame(out).sort_values(["class", "candidate", "policy", "outcome"]); T.to_csv(d / "summary.csv", index=False)
    save(d, "validation.json", {"passed": not fail, "failures": fail, "checks": V})
    man = json.loads((d / "manifest.json").read_text())
    man.update({"finished_seconds": round(time.time() - t0, 1), "draws_ok": int(len(ok)), "draws_failed": int(len(failed)),
                "scope_note": "Intervals cover sampling of cases, donor availability and fold split. They do not cover whether the wait (S1) is clinically true or whether the structural model holds in the hospital."})
    (d / "manifest.json").write_text(json.dumps(man, indent=1, default=str))
    print(T[["candidate", "policy", "outcome", "difference", "lo95", "hi95", "boot_se", "engine_replication_mean_difference", "old_closed_form_difference"]].round(3).to_string(index=False))
    print("failures:", fail); print(d)


if __name__ == "__main__":
    main()
