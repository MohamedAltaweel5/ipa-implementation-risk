"""Cross-fitted closed form and case bootstrap for the TP1 and TP2 estimands.

A statistical calculation on the recorded log. It runs no simulation and changes no
engine code. It reuses the engine's own definitions: `folds` (5 folds, stratified by a
recorded antibiotic), `DonorPool` (donor rule, gated lags, MIN_POOL), `gated_lag`,
`ungated_start` and `candidates.eligible`.

Estimand, the same as the engine's replication mean:
    theta = mean over fold splits s of [ mean over the primary cohort of p_i(s) ] - baseline
    TP1  p_i(s) = share of the training-fold donor lags d with  e0_i + d  meeting the target
                  (the exact expectation of one uniform donor draw)
    TP2  p_i(s) = 1 if  e0_i + Q(u_i)  meets the target, Q and u as in DonorPool.rank_matched
    TP0  p_i    = 1 if  e0_i + own lag  meets the target (no donors)
Patients a candidate does not change keep their recorded result.

The interval does not cover whether the assumed wait (S1) is real, or whether the
structural model holds in the hospital.
"""
from __future__ import annotations
from dataclasses import replace
import numpy as np

from .candidates import eligible
from .fidelity import folds
from .metrics import EPS
from .timing import DonorPool, PoolTooSmall, direct_donor_lag, gated_lag, is_lactate_first, ungated_start

K = 5
OUTCOMES = (("att_1h_R", 1.0, "R"), ("att_3h_R", 3.0, "R"), ("att_1h_S", 1.0, "S"), ("att_3h_S", 3.0, "S"))


def primary(p) -> bool:
    """The primary timing cohort, as metrics.row defines it on a recorded trace."""
    a, s = p.first("A"), p.first("S")
    return a is not None and a >= 0 and s is not None and a >= s - EPS


def original_id(cid: str) -> str:
    return cid.split("#", 1)[0]


class Cohort:
    """Primary patients of a case list, as arrays."""

    def __init__(self, cases):
        self.p = [c for c in cases if primary(c)]
        f = lambda g: np.array([g(p) for p in self.p], float)
        self.A, self.S, self.e0 = f(lambda p: p.first("A")), f(lambda p: p.first("S")), f(ungated_start)
        self.gated = np.array([is_lactate_first(p) for p in self.p])
        self.own = np.array([gated_lag(p) if g else np.nan for p, g in zip(self.p, self.gated)])
        self.orig = [original_id(p.cid) for p in self.p]
        self._el = {}

    def elig(self, spec):
        k = None if spec is None else spec.candidate_id
        if k not in self._el:
            self._el[k] = np.array([eligible(p, spec) for p in self.p], bool)
        return self._el[k]

    def z(self, origin):
        return self.S if origin == "S" else np.zeros(len(self.p))


def met(new_a, z, target):
    """Same comparison as metrics.met applied to the executed time."""
    return (new_a - z <= target + EPS)


def baseline(coh: Cohort, target, origin) -> np.ndarray:
    return met(coh.A, coh.z(origin), target).astype(float)


def tp2_lags(pool: DonorPool, own: np.ndarray) -> np.ndarray:
    """Vectorised DonorPool.rank_matched; tested equal to it value by value."""
    g = np.asarray(pool.gated, float)
    lo, hi = np.searchsorted(g, own, "left"), np.searchsorted(g, own, "right")
    u = np.clip((lo + hi) / 2 / len(g), 0.0, 1.0)
    return np.quantile(pool.sorted, u)


def patient_values(coh, labels, pools, spec, policy, target, origin):
    """Per-patient probability of meeting the target under one fold split."""
    z = coh.z(origin)
    out = baseline(coh, target, origin)
    el = coh.elig(spec)
    if not el.any():
        return out
    if policy == "TP0":
        out[el] = met(coh.e0[el] + coh.own[el], z[el], target)
        return out
    for f, pool in pools.items():
        m = el & (labels == f)
        if not m.any():
            continue
        if policy == "TP1":
            lim = target + EPS + z[m] - coh.e0[m]
            out[m] = np.searchsorted(pool.sorted, lim, "right") / len(pool.lags)
        elif policy == "TP2":
            out[m] = met(coh.e0[m] + tp2_lags(pool, coh.own[m]), z[m], target)
        else:
            raise ValueError(policy)
    return out


def build_split(cases, case_labels, coh):
    """Training-fold pools and the cohort's fold labels for one split. Raises PoolTooSmall."""
    pools = {f: DonorPool([c for c, l in zip(cases, case_labels) if l != f]) for f in range(K)}
    if any(len(p.gated) == 0 for p in pools.values()):
        raise PoolTooSmall("no gated training patient for the rank-matched rule")
    lab_of = {c.cid: l for c, l in zip(cases, case_labels)}
    return pools, np.array([lab_of[p.cid] for p in coh.p])


def evaluate(cases, split_labels, specs, policies=("TP1", "TP2")):
    """Per split: baseline and candidate percentages for every outcome.
    Returns {(spec_name, policy, outcome): array over splits} and baseline per outcome,
    plus per-split pass-probability arrays kept for the Monte Carlo check."""
    coh = Cohort(cases)
    base = {k: 100 * baseline(coh, t, o).mean() for k, t, o in OUTCOMES}
    res, probs = {}, {}
    for s, lab in enumerate(split_labels):
        pools, clab = build_split(cases, lab, coh)
        for sp in specs:
            for pol in policies:
                for k, t, o in OUTCOMES:
                    v = patient_values(coh, clab, pools, sp, pol, t, o)
                    res.setdefault((sp.candidate_name, pol, k), []).append(100 * v.mean())
                    probs.setdefault((sp.candidate_name, pol, k), []).append(v)
    return {k: np.array(v) for k, v in res.items()}, base, probs, coh


# --- the earlier closed form: in-cohort donors, no folds (validation only) -------------
def in_cohort_values(coh, spec, policy, target, origin):
    """Reproduces stats.Arrays.attain with donors taken from the cohort itself."""
    z = coh.z(origin)
    out = baseline(coh, target, origin)
    el = coh.elig(spec)
    lim = target + EPS + z - coh.e0
    donor = np.array([np.nan if direct_donor_lag(p) is None else direct_donor_lag(p) for p in coh.p])
    is_d = ~np.isnan(donor)
    donors = np.sort(donor[is_d])
    if policy == "TP1":
        n = np.searchsorted(donors, lim, "right")
        own_met = np.where(is_d, np.nan_to_num(donor) <= lim, False)
        v = (n - own_met) / (len(donors) - is_d)
    else:
        g = np.sort(coh.own[coh.gated]); o = np.nan_to_num(coh.own)
        u = (np.searchsorted(g, o, "left") + np.searchsorted(g, o, "right")) / 2 / len(g)
        v = np.quantile(donors, np.clip(u, 0, 1)) <= lim
    return np.where(el, v, out)


# --- bootstrap --------------------------------------------------------------------------
def resample(P, rng):
    """Case bootstrap of the whole log. Copies get unique ids; returns cases and originals."""
    idx = np.sort(rng.integers(len(P), size=len(P)))
    seen, cases = {}, []
    for i in idx:
        k = seen.get(i, 0); seen[i] = k + 1
        cases.append(replace(P[i], cid=f"{P[i].cid}#{k}"))
    return cases, sorted(seen)


def draw_splits(P, uniq, cases, m, root, b):
    """M fresh splits: folds() on the unique originals, labels passed to every copy."""
    base = [P[i] for i in uniq]
    out = []
    for j in range(m):
        lab = folds(base, j, seed=[root, b])
        of = {p.cid: l for p, l in zip(base, lab)}
        out.append(np.array([of[original_id(c.cid)] for c in cases]))
    return out


def check_copies(cases, split_labels) -> dict:
    """Copies share a fold; pools keep multiplicity; no case is in its own pool."""
    bad_fold = 0
    for lab in split_labels:
        f = {}
        for c, l in zip(cases, lab):
            o = original_id(c.cid)
            if f.setdefault(o, l) != l:
                bad_fold += 1
    lab = split_labels[0]
    donors = [c for c in cases if direct_donor_lag(c) is not None]
    mult_ok, own_ok = True, True
    for fo in range(K):
        train = [c for c, l in zip(cases, lab) if l != fo]
        pool = DonorPool(train) if len(train) else None
        n_donor_copies = sum(direct_donor_lag(c) is not None for c in train)
        mult_ok &= pool is not None and len(pool.lags) == n_donor_copies
        held = {original_id(c.cid) for c, l in zip(cases, lab) if l == fo}
        own_ok &= not (held & {original_id(c) for c in pool.ids})
    return {"copies_split_across_folds": bad_fold, "multiplicity_kept": bool(mult_ok),
            "own_case_in_own_pool": not own_ok, "donor_copies": len(donors)}
