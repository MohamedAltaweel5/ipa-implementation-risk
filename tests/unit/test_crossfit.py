"""Cross-fitted bootstrap: synthetic checks that need no event log."""
from types import SimpleNamespace
import numpy as np
import pytest

from src.phase3_des import crossfit as X
from src.phase3_des.process import Event, Patient
from src.phase3_des.timing import DonorPool, PoolTooSmall

ANY = SimpleNamespace(candidate_id="test", candidate_name="T", attribute=None)


def mk(cid, i, **t):
    ev = sorted((Event(c, 1, v) for c, v in t.items()), key=lambda e: e.time)
    return Patient(cid, tuple(ev), {}, i)


def log(n_donor=60, n_gated=40, seed=1):
    r = np.random.default_rng(seed); P = []
    for i in range(n_donor):                      # sepsis triage directly followed by antibiotics
        s = r.uniform(0, .5); P.append(mk(f"d{i}", i, R=0.0, S=s, A=s + r.exponential(.6)))
    for i in range(n_gated):                      # lactate before antibiotics
        s = r.uniform(0, .5); l = s + r.uniform(0, .5)
        P.append(mk(f"g{i}", n_donor + i, R=0.0, S=s, L=l, A=l + r.exponential(1.5)))
    return P


def test_tp2_vectorised_equals_rank_matched():
    P = log(); pool = DonorPool(P)
    own = np.array([X.gated_lag(p) for p in P if X.is_lactate_first(p)] + [0.0, 1e3])
    assert np.array_equal(X.tp2_lags(pool, own), np.array([pool.rank_matched(o) for o in own]))


def test_tp1_probability_by_hand():
    train = log(n_gated=5)
    pool = DonorPool(train)
    p = mk("x", 999, R=0.0, S=0.2, L=0.4, A=2.0)
    coh = X.Cohort([p]); lab = np.array([0])
    v = X.patient_values(coh, lab, {0: pool}, ANY, "TP1", 1.0, "R")
    assert v[0] == pytest.approx(np.mean(pool.lags <= 1.0 - 0.2 + 1e-9))
    w = X.patient_values(coh, lab, {0: pool}, ANY, "TP0", 1.0, "R")
    assert w[0] == float(0.2 + (2.0 - 0.4) <= 1.0)


def test_copies_share_fold_keep_multiplicity_never_own_donor():
    P = log(n_donor=150, n_gated=60)
    for b in range(5):
        rng = np.random.default_rng(b)
        cases, uniq = X.resample(P, rng)
        assert len({c.cid for c in cases}) == len(cases)                 # unique copy ids
        assert len(cases) - len(uniq) > 0                                 # some cases drawn twice
        splits = X.draw_splits(P, uniq, cases, 3, 7, b)
        chk = X.check_copies(cases, splits)
        assert chk["copies_split_across_folds"] == 0
        assert chk["multiplicity_kept"] and not chk["own_case_in_own_pool"]


def test_pool_below_minimum_is_raised_not_repaired():
    P = log(n_donor=20, n_gated=40)
    lab = np.arange(len(P)) % X.K
    with pytest.raises(PoolTooSmall):
        X.build_split(P, lab, X.Cohort(P))


def test_unaffected_patients_keep_recorded_result():
    P = log(n_donor=60, n_gated=10); pool = DonorPool(P)
    coh = X.Cohort(P); lab = np.zeros(len(coh.p), int)
    v = X.patient_values(coh, lab, {0: pool}, ANY, "TP1", 1.0, "R")
    base = X.baseline(coh, 1.0, "R")
    assert np.array_equal(v[~coh.gated], base[~coh.gated])
