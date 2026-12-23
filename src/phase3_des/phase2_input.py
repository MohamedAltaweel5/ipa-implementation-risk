"""The only door between Phase II and Phase III.

There is no built-in candidate and no default file. A missing, invalid or edited artifact
stops the run. Eligible and diagnostic candidates leave through different functions.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

from .candidates import Spec

SCHEMA = "phase2-candidates/1.0"
NEEDED = ("candidate_id", "candidate_name", "filtering_status", "transformation_type", "transformation_parameters",
          "assumptions", "phase3_eligibility", "structures_to_run", "constraint_results", "configuration_version")
ELIGIBLE_STATUS = ("ACCEPTED", "CONDITIONAL")


class Phase2InputError(ValueError):
    pass


def load(path) -> dict:
    p = Path(path)
    if not p.is_file():
        raise Phase2InputError(f"no Phase II output at {p}; Phase III has no candidates of its own")
    try:
        art = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise Phase2InputError(f"{p} is not valid JSON: {e}") from None
    if art.get("schema") != SCHEMA:
        raise Phase2InputError(f"schema {art.get('schema')!r}, expected {SCHEMA!r}")
    body = {k: v for k, v in art.items() if k != "content_sha256"}
    if hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest() != art.get("content_sha256"):
        raise Phase2InputError("checksum mismatch: the file was changed after Phase II wrote it")
    ids = [c.get("candidate_id") for c in art["candidates"]]
    if len(set(ids)) != len(ids):
        raise Phase2InputError("duplicate candidate IDs")
    for c in art["candidates"]:
        miss = [k for k in NEEDED if k not in c]
        if miss:
            raise Phase2InputError(f"{c.get('candidate_id')}: missing {miss}")
        path_, st = c["phase3_eligibility"]["path"], c["filtering_status"]
        if path_ == "ELIGIBLE" and st not in ELIGIBLE_STATUS:
            raise Phase2InputError(f"{c['candidate_id']}: {st} cannot be eligible")
        bad = [r["code"] for r in c["constraint_results"] if r["outcome"] in ("VIOLATED", "NOT_ESTABLISHED")]
        if st in ELIGIBLE_STATUS and bad:
            raise Phase2InputError(f"{c['candidate_id']}: {st} contradicts {bad}")
        if st == "CONDITIONAL" and not c["assumptions"]["candidate"]:
            raise Phase2InputError(f"{c['candidate_id']}: conditional without a stated condition")
    return art


def _spec(c, art, cls) -> Spec:
    t = c["transformation_parameters"]
    cond = tuple(c["assumptions"]["candidate"]) + tuple(f"{k}: {v}" for k, v in sorted(c["assumptions"]["benchmark"].items()))
    return Spec(c["candidate_id"], c["candidate_name"], c["transformation_type"], t["first"], t["target"],
                (t["selector"] or {}).get("attribute"), c["filtering_status"], cls, cond, tuple(c["structures_to_run"]), art["content_sha256"], t.get("min_gap_minutes", 0.0))


def eligible_specs(art: dict) -> list:
    return [_spec(c, art, "ELIGIBLE") for c in art["candidates"] if c["phase3_eligibility"]["path"] == "ELIGIBLE"]


def _find(art, key):
    hit = [c for c in art["candidates"] if key in (c["candidate_id"], c["candidate_name"])]
    if not hit:
        raise Phase2InputError(f"{key!r} is not in the Phase II output")
    return hit[0]


def eligible_spec(art: dict, key: str) -> Spec:
    c = _find(art, key)
    if c["phase3_eligibility"]["path"] != "ELIGIBLE":
        raise Phase2InputError(f"{key}: {c['filtering_status']}, path {c['phase3_eligibility']['path']}; refused by the eligible pipeline")
    return _spec(c, art, "ELIGIBLE")


def diagnostic_specs(art: dict, keys) -> list:
    """Only candidates named by the caller, and only those marked diagnostic."""
    keys = list(keys)
    if not keys:
        raise Phase2InputError("name the candidates for a diagnostic run")
    out = []
    for k in keys:
        c = _find(art, k)
        if c["phase3_eligibility"]["path"] != "DIAGNOSTIC":
            raise Phase2InputError(f"{k}: path {c['phase3_eligibility']['path']}; not a diagnostic candidate")
        out.append(_spec(c, art, "DIAGNOSTIC"))
    return out
