"""Runtime order rules. They flag breaches; they never create events or change times."""
from __future__ import annotations
from pathlib import Path
import yaml

from .process import CODE

_RULES = yaml.safe_load((Path(__file__).resolve().parents[2] / "config" /
                         "clinical_rules.yaml").read_text())["rules"]
PAIRS = [(r["id"], CODE[r["before"]], CODE[a]) for r in _RULES
         if r["type"] == "precedence" for a in r["after"]]
EPS = 1e-9


def breaches(first: dict) -> set:
    """first: code -> first time. A pair with an unrecorded member is not assessed."""
    return {(rid, b, a) for rid, b, a in PAIRS
            if b in first and a in first and first[b] > first[a] + EPS}


def runtime_breaches(p, trace) -> dict:
    rec = {}
    for e in p.events:
        rec.setdefault(e.code, e.time)
    sim = {}
    for e in trace.visible():
        sim.setdefault(CODE[e.activity], e.event_time)
    before, after = breaches(rec), breaches(sim)
    return {"inherited": sorted(before & after), "introduced": sorted(after - before)}
