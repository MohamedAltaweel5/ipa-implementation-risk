"""Cross-fitted closed form and case bootstrap for any link. Same estimand, folds, donor rule
and seeds as crossfit.py, which is defined for lactate and antibiotics; tested equal to the
engine and, for that pair, to the stored bootstrap. A calculation, not a simulation."""
from __future__ import annotations
import numpy as np

from .fidelity import folds
from .metrics import EPS
from .process import CODE, build, link_structure, name
from .timing import MIN_POOL, donor_after, in_sequence

K = 5


class _Stub:
    """What folds() needs from a patient."""
    __slots__ = ("a",)

    def __init__(self, a):
        self.a = a

    def first(self, code):
        return self.a


class Link:
    """One link as arrays over all cases. Hours."""

    def __init__(self, patients, spec, gate, in_cohort, targets, floor=True):
        x, y, gap = CODE[spec.first], CODE[spec.target], spec.min_gap_minutes
        n = len(patients); nan = np.full(n, np.nan)
        self.y, self.e0, self.own, self.donor, self.s = nan.copy(), nan.copy(), nan.copy(), nan.copy(), nan.copy()
        self.cohort, self.seq = np.zeros(n, bool), np.zeros(n, bool)
        lag, st = donor_after(gate, y), link_structure("S0", spec.first, spec.target, gap)
        for i, p in enumerate(patients):
            self.cohort[i] = in_cohort(p, y); v = lag(p)
            self.donor[i] = np.nan if v is None else v
            self.s[i] = np.nan if p.first("S") is None else p.first("S")
            if self.cohort[i]:
                g, t = build(p, st, "M1"); q = [t[k] for k in g[name(y)].parents]
                self.y[i], self.e0[i] = p.first(y), max(q + [0.0] * floor) if q else np.nan   # not before registration
                if in_sequence(p, x, y, gap):
                    self.seq[i] = True; self.own[i] = p.first(y) - max(self.e0[i], p.first(x))
        self.targets = targets

    def values(self, policy, lab, w):
        """Per case: probability of meeting each target. w: how often the case is in the sample.
        Returns None if a training fold has too few donors."""
        z = {n: np.where(o == "S", self.s, 0.0) for n, _, o in self.targets}
        out = {n: np.where(self.cohort, self.y - z[n] <= h + EPS, 0).astype(float) for n, h, _ in self.targets}
        if policy == "TP0":
            for n, h, _ in self.targets:
                out[n][self.seq] = self.e0[self.seq] + self.own[self.seq] - z[n][self.seq] <= h + EPS
            return out
        isd = ~np.isnan(self.donor)
        for f in range(K):
            tr = lab != f; q = tr & isd; donors = np.sort(np.repeat(self.donor[q], w[q])); m = self.seq & (lab == f) & (w > 0)
            if len(donors) < MIN_POOL:
                return None
            if policy == "TP2":
                g = np.sort(np.repeat(self.own[tr & self.seq], w[tr & self.seq]))
                u = (np.searchsorted(g, self.own[m], "left") + np.searchsorted(g, self.own[m], "right")) / 2 / len(g)
                new = self.e0[m] + np.quantile(donors, np.clip(u, 0, 1))
            for n, h, _ in self.targets:
                out[n][m] = np.searchsorted(donors, h + EPS + z[n][m] - self.e0[m], "right") / len(donors) if policy == "TP1" else new - z[n][m] <= h + EPS
        return out

    def effect(self, policy, labels, w):
        """target -> percentage points against the record, mean over the fold splits."""
        ww = w * self.cohort; base = {n: np.where(self.cohort, self.y - (self.s if o == "S" else 0.0) <= h + EPS, 0) for n, h, o in self.targets}
        acc = {n: [] for n in base}
        for lab in labels:
            v = self.values(policy, lab, w)
            if v is None:
                return None
            for n in acc:
                acc[n].append(100 * ((v[n] - base[n]) * ww).sum() / ww.sum())
        return {n: float(np.mean(a)) for n, a in acc.items()}


def draw(stubs, root, b, m):
    """The bootstrap sample and fold splits of crossfit.resample and crossfit.draw_splits."""
    n = len(stubs)
    rng = np.random.default_rng(np.random.SeedSequence(root, spawn_key=(b,)))
    w = np.bincount(rng.integers(n, size=n), minlength=n); uniq = np.flatnonzero(w)
    base, labels = [stubs[i] for i in uniq], []
    for j in range(m):
        lab = np.full(n, -1); lab[uniq] = folds(base, j, seed=[root, b]); labels.append(lab)
    return w, labels
