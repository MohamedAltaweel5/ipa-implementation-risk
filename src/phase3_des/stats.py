"""Paired patient-level statistics. The patient bootstrap rebuilds the donor pool in
every draw, so donor uncertainty is included."""
from __future__ import annotations
import numpy as np

from .candidates import eligible
from .timing import direct_donor_lag, gated_lag, is_lactate_first, ungated_start

EPS = 1e-9


class Arrays:
    """Primary cohort as arrays, for closed-form expectations under each policy."""

    def __init__(self, patients):
        ps = [p for p in patients if p.first("A") is not None and p.first("A") >= 0]
        self.p = ps
        f = lambda g: np.array([g(p) for p in ps], float)
        self.A, self.S, self.e0 = f(lambda p: p.first("A")), f(lambda p: p.first("S")), f(ungated_start)
        self.gated = np.array([is_lactate_first(p) for p in ps])
        self.own = np.array([gated_lag(p) if is_lactate_first(p) else np.nan for p in ps])
        self.donor = f(lambda p: np.nan if direct_donor_lag(p) is None else direct_donor_lag(p))
        self._elig = {}

    def elig(self, spec):
        if spec not in self._elig:
            self._elig[spec] = np.array([eligible(p, spec) for p in self.p], bool)
        return self._elig[spec]

    def attain(self, idx, cand, policy, target, origin="R", theta=None, overhead=0.0, donors=None):
        """Per-patient probability of meeting the target; exact over the donor pool."""
        A, e0, el = self.A[idx], self.e0[idx], self.elig(cand)[idx]
        z = self.S[idx] if origin == "S" else 0.0
        out = (A - z <= target + EPS).astype(float)
        if not el.any():
            return out
        lim = (target + EPS + z - e0 - overhead)
        if policy == "TP0":
            v = self.own[idx] <= lim
        elif policy == "TP3":
            v = (1 - theta) * (A - e0) <= lim
        else:
            if donors is None:
                d = self.donor[idx]; donors = np.sort(d[~np.isnan(d)])
            if policy == "TP1":
                n = np.searchsorted(donors, lim, side="right")
                own = self.donor[idx]              # leave a patient's own lag out
                is_d = ~np.isnan(own)
                own_met = np.where(is_d, np.nan_to_num(own) <= lim, False)
                v = (n - own_met) / (len(donors) - is_d)
            else:
                g = np.sort(self.own[idx][self.gated[idx]])
                o = np.nan_to_num(self.own[idx])
                u = (np.searchsorted(g, o, "left") + np.searchsorted(g, o, "right")) / 2 / len(g)
                v = np.quantile(donors, np.clip(u, 0, 1)) <= lim
        return np.where(el, v, out)


def censoring_aware(arr: Arrays, idx=None):
    """Kaplan-Meier distribution of the S->A lag, with lactate ending follow-up.

    The S->A donors are patients whose antibiotics came before the next record. That rule
    over-represents short lags. Here a patient whose lactate came first contributes the
    time up to lactate as 'not yet treated'. Assumes lactate timing carries no information
    about antibiotic timing, which a shared trigger would violate.
    Returns (lags, weights, unobserved mass, number at risk at 1 h)."""
    ob = []
    for i in (range(len(arr.p)) if idx is None else idx):
        p = arr.p[i]; s, l, a = arr.e0[i], p.first("L"), arr.A[i]
        if l is None or l > s:
            first_l = np.inf if l is None else l
            ob.append((min(a, first_l) - s, a <= first_l))
    ob.sort(key=lambda x: (x[0], not x[1]))
    surv, ts, ws = 1.0, [], []
    for i, (t, event) in enumerate(ob):
        if event:
            step = surv / (len(ob) - i); ts.append(t); ws.append(step); surv -= step
    return np.array(ts), np.array(ws), max(surv, 0.0), sum(t >= 1 for t, _ in ob)


def attain_weighted(arr, idx, cand, target, ts, ws, origin="R"):
    """Attainment when the new lag follows (ts, ws); unobserved mass counts as missed."""
    base = arr.attain(idx, None, None, target, origin)
    z = arr.S[idx] if origin == "S" else 0.0
    cum = np.r_[0, np.cumsum(ws)]
    return np.where(arr.elig(cand)[idx], cum[np.searchsorted(ts, target + EPS + z - arr.e0[idx], "right")], base)


def bootstrap(arr: Arrays, specs, draws=2000, seed=20261215):
    """specs: name -> (cand, policy, target, origin). Returns point estimates and draws of
    the paired difference from baseline, in percentage points."""
    n = len(arr.p); rng = np.random.default_rng(seed); full = np.arange(n)
    diff = lambda idx, s: 100 * np.mean(arr.attain(idx, s[0], s[1], s[2], s[3]) - arr.attain(idx, None, None, s[2], s[3]))
    point = {k: diff(full, s) for k, s in specs.items()}
    D = np.empty((draws, len(specs)))
    for b in range(draws):
        idx = rng.integers(n, size=n)
        D[b] = [diff(idx, s) for s in specs.values()]
    return point, {k: D[:, j] for j, k in enumerate(specs)}


def percentile(v):
    return [float(x) for x in np.quantile(v, (.025, .975))]


def simultaneous(points: dict, draws: dict) -> dict:
    """Max-t intervals over a family of contrasts. Contrasts that are zero in every draw
    are zero by construction and are returned as such."""
    live = [k for k in points if np.std(draws[k]) > 1e-12]
    if live:
        se = {k: np.std(draws[k], ddof=1) for k in live}
        t = np.max([np.abs(draws[k] - points[k]) / se[k] for k in live], axis=0)
        c = float(np.quantile(t, .95))
    return {k: {"difference": points[k], "sim95": [points[k] - c * se[k], points[k] + c * se[k]] if k in live else [points[k]] * 2,
                "by_construction": k not in live} for k in points}


def mc_interval(x):
    from scipy.stats import t
    x = np.asarray(x, float)
    if len(x) < 2 or x.std() < 1e-12:
        return {"mean": float(x.mean()), "mc95": None, "replications": len(x)}
    h = t.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return {"mean": float(x.mean()), "mc95": [float(x.mean() - h), float(x.mean() + h)], "replications": len(x)}
