"""The versioned Phase II output. Deterministic bytes; a checksum over the content."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

SCHEMA = "phase2-candidates/1.0"
FIELDS = ("candidate_id", "candidate_name", "candidate_version", "origin", "generated_by_heuristic", "related_deviations",
          "benchmark_references", "applicability", "preconditions", "constraint_results", "filtering_status", "status_strict",
          "transformation_type", "transformation_parameters", "affected_activities", "affected_relationships",
          "expected_mechanism", "assumptions", "evidence_references", "populations", "claims", "ex_ante_scores", "priority",
          "phase3_eligibility", "configuration_version")


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def seal(content: dict) -> dict:
    for c in content["candidates"]:
        miss = [f for f in FIELDS if f not in c]
        if miss:
            raise ValueError(f"{c.get('candidate_id')}: missing {miss}")
    body = {"schema": SCHEMA, **content}
    return {**body, "content_sha256": digest(body)}


def write(art: dict, path) -> Path:
    p = Path(path)
    p.write_text(json.dumps(art, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return p
