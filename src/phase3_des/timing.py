"""Lag sources and timing policies.

TP0  A' = S + (A - g)                 own lag, g = max(S, L)
TP1  A' = S + d                       d drawn from training-fold S->A donors
TP2  A' = S + Q(u)                    u = rank of A - g among gated training patients
TP3  A' = S + (1 - theta)(A - S)      partial attribution

None of these is an estimate of what would have happened. No policy caps a new time at
the recorded time.
"""
from __future__ import annotations
from bisect import bisect_left, bisect_right
import numpy as np

from .process import _COND, name

POLICIES = ("TP0", "TP1", "TP2", "TP3")
MIN_POOL = _COND["numbers"]["min_donors"]   # project convention, not a published standard
ROOT_SEED = 20261215
_CODE_ID = {"R": 1, "T": 2, "S": 3, "L": 4, "F": 5, "A": 6, "TX": 7, "ROUTE": 8}


class PoolTooSmall(ValueError):
    pass


def stream(replication: int, patient_index: int, node: str, root: int = ROOT_SEED):
    """One generator per (replication, patient, activity instance). It does not depend on
    the candidate, on other patients or on execution order."""
    code, _, occ = node.partition("#")
    ss = np.random.SeedSequence(root, spawn_key=(replication, patient_index,
                                                 _CODE_ID[code], int(occ or 1)))
    return np.random.default_rng(ss)


def recorded_lags(g: dict, t: dict) -> dict:
    """Own lag of each node after its parents, under graph g. Initial nodes have none."""
    return {n: t[n] - max(t[q] for q in node.parents)
            for n, node in g.items() if node.parents}


def direct_donor_lag(p) -> float | None:
    """S->A lag if antibiotics is the first event recorded after sepsis triage."""
    ev = p.events
    for x, y in zip(ev, ev[1:]):
        if x.code == "S" and y.code == "A":
            return y.time - x.time
    return None


def is_lactate_first(p) -> bool:
    l, a = p.first("L"), p.first("A")
    return l is not None and a is not None and l < a


def in_sequence(p, x: str, y: str, gap_minutes: float) -> bool:
    """y recorded after x by more than the limit under which two records count as together."""
    a, b = p.first(x), p.first(y)
    return a is not None and b is not None and b - a > gap_minutes / 60 + 1e-9


def donor_after(gate: str, y: str):
    """Lag gate -> y in patients where y is the next event recorded after the gate."""
    def lag(p):
        for a, b in zip(p.events, p.events[1:]):
            if a.code == gate and b.code == y:
                return b.time - a.time
        return None
    return lag


def ungated_start(p) -> float:
    """When antibiotics could start if only the rule arcs (S, and T if recorded first)
    applied. Equals S in every patient whose ER triage precedes sepsis triage."""
    s, tr, a = p.first("S"), p.first("T"), p.first("A")
    return max(s, tr) if tr is not None and tr <= a else s


def gated_lag(p) -> float:
    return p.first("A") - max(ungated_start(p), p.first("L"))


class DonorPool:
    def __init__(self, training, minimum: int = MIN_POOL, donor_lag=direct_donor_lag, gated=None):
        pairs = [(p.cid, donor_lag(p)) for p in training]
        self.by_id = {c: d for c, d in pairs if d is not None}
        self.ids = sorted(self.by_id)
        self.lags = np.array([self.by_id[c] for c in self.ids])
        self.sorted = np.sort(self.lags)
        self.gated = sorted(gated_lag(p) for p in training
                            if is_lactate_first(p) and p.first("S") is not None) if gated is None else sorted(gated)
        self.minimum = minimum
        if len(self.lags) < minimum:
            raise PoolTooSmall(f"{len(self.lags)} donors, {minimum} required; no fallback pool is used")

    def draw(self, rng, cid) -> float:
        lags = self.lags
        if cid in self.by_id:        # never one's own donor
            lags = np.array([self.by_id[c] for c in self.ids if c != cid])
        return float(lags[int(rng.random() * len(lags))])

    def rank_matched(self, own: float) -> float:
        """Mid-rank of `own` among gated training lags, mapped to the donor quantile."""
        lo, hi = bisect_left(self.gated, own), bisect_right(self.gated, own)
        u = min(max((lo + hi) / 2 / len(self.gated), 0.0), 1.0)
        return float(np.quantile(self.sorted, u))


def replay_source(t: dict, own: dict, override: dict | None = None):
    """Own recorded lags, except for nodes listed in `override`."""
    override = override or {}

    def source(_patient, tr, _clock):
        if tr.name in override:
            return override[tr.name]
        if tr.name in own:
            return own[tr.name], "own"
        return t[tr.name], "initial"
    return source


def new_lag(policy, p, x: str, y: str, start: float, pool=None, replication=0, overhead=0.0):
    """As new_abx_lag, for any link. `start`: when y could start without the wait for x."""
    own = p.first(y) - max(start, p.first(x))
    if policy == "TP0":
        v = own
    elif policy == "TP1":
        v = pool.draw(stream(replication, p.index, name(y)), p.cid)
    elif policy == "TP2":
        v = pool.rank_matched(own)
    else:
        raise ValueError(policy)
    return v + overhead, policy


def new_abx_lag(policy, p, pool=None, replication=0, theta=None, overhead=0.0):
    """Lag of antibiotics after sepsis triage once the lactate gate has been removed."""
    if policy == "TP0":
        v = gated_lag(p)
    elif policy == "TP1":
        v = pool.draw(stream(replication, p.index, name("A")), p.cid)
    elif policy == "TP2":
        v = pool.rank_matched(gated_lag(p))
    elif policy == "TP3":
        v = (1 - theta) * (p.first("A") - ungated_start(p))
    else:
        raise ValueError(policy)
    return v + overhead, policy
