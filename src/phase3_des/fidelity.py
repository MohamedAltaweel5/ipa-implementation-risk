"""Baseline fidelity: a generative model fitted on training patients, compared with
patients it has not seen. The criteria were fixed before the first run.

The model is the same graph builder, net and engine used for candidates. What it
copies from a training patient is the list of activities and their predecessors (the
route), never an interval. Each lag is drawn on its own from the pool of its activity
and predecessor set, so order and total time can come out wrong.
"""
from __future__ import annotations
import hashlib
import json
from dataclasses import replace
import numpy as np
from scipy.stats import wasserstein_distance

from .engine import execute
from .metrics import met, row
from .model import Node, net_from_graph
from .process import CODE, build
from .timing import MIN_POOL, recorded_lags

ORDER = {c: i for i, c in enumerate("RTSLFA")}
PAIRS = (("S", "L"), ("L", "A"), ("F", "A"), ("L", "F"))
CONTROLS = ("abx_plus_30min", "order_reversed_in_half", "lags_shuffled")
ATT = ("att_1h_R", "att_3h_R", "att_1h_S", "att_3h_S")
DIST = ("emd_tta_r", "emd_tta_s", "emd_cycle", "control_flow_tv", "occurrence_max", "precedence_max")
PASS_SHARE, ATT_LIMIT = 0.90, 5.0


def _key(node):
    return node.name.split("#")[0], tuple(sorted(q.split("#")[0] for q in node.parents))


class SimulationModel:
    def __init__(self, training, scenario, variant):
        self.scenario, self.variant = scenario, variant
        self.routes, pools = [], {}
        for p in training:
            g, t = build(p, scenario, variant)
            self.routes.append(g)
            for n, v in recorded_lags(g, t).items():
                pools.setdefault(_key(g[n]), []).append(v)
        by_act = {}
        for (a, _), v in pools.items():
            by_act.setdefault(a, []).extend(v)
        self.sizes = {f"{a}|{'+'.join(q)}": len(v) for (a, q), v in pools.items()}
        # Declared rule, not a silent fallback: a predecessor set seen fewer than
        # MIN_POOL times shares the pool of its activity, and the count is reported.
        self.merged = {k: len(v) for k, v in pools.items() if len(v) < MIN_POOL}
        self.pools = {k: np.array(by_act[k[0]] if k in self.merged else v) for k, v in pools.items()}
        self._nets = {}

    def hash(self):
        d = {"s": self.scenario, "v": self.variant,
             "p": {str(k): np.round(np.sort(v), 9).tolist() for k, v in sorted(self.pools.items())}}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]

    def simulate(self, n, rng, control=None):
        """n new patients. Returns rows of executed first times and metrics."""
        pools = self.pools
        if control == "lags_shuffled":
            ks = sorted(pools)
            pools = {k: pools[ks[(i + len(ks) // 2) % len(ks)]] for i, k in enumerate(ks)}
        out = []
        for i in rng.integers(len(self.routes), size=n):
            g = self.routes[i]
            if i not in self._nets:
                self._nets[i] = net_from_graph(g, "generative")

            def src(_p, tr, _c):
                node = g[tr.name]
                if node.initial_time is not None:
                    return node.initial_time, "initial"
                v = pools[_key(node)]
                x = float(v[int(rng.random() * len(v))])
                if control == "abx_plus_30min" and tr.name == "A#1":
                    x += 0.5
                return x, "pool"
            tr = execute(self._nets[i], _Sim, src)
            if control == "order_reversed_in_half" and rng.random() < 0.5:
                _swap(tr)
            out.append(describe(_Sim, tr))
        return out


class _Sim:
    cid = "sim"


def _swap(tr):
    l = next((i for i, e in enumerate(tr.events) if e.name == "L#1"), None)
    a = next((i for i, e in enumerate(tr.events) if e.name == "A#1"), None)
    if l is not None and a is not None:
        x, y = tr.events[l].event_time, tr.events[a].event_time
        tr.events[l] = replace(tr.events[l], event_time=y)
        tr.events[a] = replace(tr.events[a], event_time=x)


def describe(p, tr):
    r = row(p, tr)
    ev = sorted((round(e.event_time * 3600), ORDER[CODE[e.activity]]) for e in tr.visible())
    r["seq"] = tuple(c for _, c in ev)
    f = {}
    for t, c in ev:
        f.setdefault(c, t)
    r["firsts"] = f
    return r


def _bigrams(rows):
    c = {}
    for r in rows:
        s = (-1,) + r["seq"] + (-2,)
        for k in zip(s, s[1:]):
            c[k] = c.get(k, 0) + 1
    n = sum(c.values())
    return {k: v / n for k, v in c.items()}


def features(rows):
    pr = [r for r in rows if r["primary"]]
    col = lambda k, rs: np.array([r[k] for r in rs], float)
    att = {f"att_{h}h_{o}": 100 * np.mean([met(r[f"tta_{o.lower()}"], h) for r in pr])
           for h in (1, 3) for o in "RS"}
    prec = {}
    for x, y in PAIRS:
        b = [r["firsts"] for r in rows if ORDER[x] in r["firsts"] and ORDER[y] in r["firsts"]]
        prec[x + y] = np.mean([f[ORDER[x]] < f[ORDER[y]] for f in b]) if b else np.nan
    return {"tta_r": col("tta_r", pr), "tta_s": col("tta_s", pr), "cycle": col("cycle", rows),
            "bi": _bigrams(rows), "occ": np.array([np.mean([i in r["firsts"] for r in rows]) for i in range(6)]),
            "prec": prec, **att}


def distance(a, b):
    """a = simulated (or first real sample), b = observed."""
    ks = set(a["bi"]) | set(b["bi"])
    d = {"emd_tta_r": wasserstein_distance(a["tta_r"], b["tta_r"]),
         "emd_tta_s": wasserstein_distance(a["tta_s"], b["tta_s"]),
         "emd_cycle": wasserstein_distance(a["cycle"], b["cycle"]),
         "control_flow_tv": 0.5 * sum(abs(a["bi"].get(k, 0) - b["bi"].get(k, 0)) for k in ks),
         "occurrence_max": float(np.max(np.abs(a["occ"] - b["occ"]))),
         "precedence_max": float(np.nanmax([abs(a["prec"][k] - b["prec"][k]) for k in a["prec"]]))}
    for k in ATT:
        d[k] = a[k] - b[k]
    return d


def folds(patients, repeat, k=5, seed=20261215):
    """Patient-level folds, stratified by a recorded in-window antibiotic event."""
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(9, repeat)))
    lab = np.empty(len(patients), int)
    strat = np.array([p.first("A") is not None for p in patients])
    for s in (True, False):
        idx = rng.permutation(np.flatnonzero(strat == s))
        lab[idx] = np.arange(len(idx)) % k
    return lab


def noise_floor(real_train, n, rng, draws=200):
    """Distances between two disjoint samples of real training patients, both of the
    size of the test fold. No model can be expected to be closer than this."""
    out = []
    for _ in range(draws):
        i = rng.permutation(len(real_train))[: 2 * n]
        a, b = ([real_train[j] for j in i[:n]], [real_train[j] for j in i[n:]])
        out.append(distance(features(a), features(b)))
    return {k: float(np.quantile(np.abs([d[k] for d in out]), 0.95)) for k in out[0]}


def gate(rows):
    """rows: list of dicts with fold, metric, distance, floor95. Returns verdict."""
    res, ok = {}, True
    for m in DIST + ATT:
        r = [x for x in rows if x["metric"] == m]
        share = float(np.mean([abs(x["distance"]) <= x["floor95"] for x in r]))
        res[m] = {"folds_passed": int(round(share * len(r))), "folds": len(r),
                  "mean_distance": float(np.mean([x["distance"] for x in r])),
                  "median_floor95": float(np.median([x["floor95"] for x in r]))}
        good = share >= PASS_SHARE
        if m in ATT:                # fold sizes are equal up to one patient
            res[m]["pooled_error_points"] = res[m]["mean_distance"]
            good = good and abs(res[m]["mean_distance"]) <= ATT_LIMIT
        res[m]["pass"] = bool(good)
        ok = ok and good
    return {"passed": bool(ok), "metrics": res}
