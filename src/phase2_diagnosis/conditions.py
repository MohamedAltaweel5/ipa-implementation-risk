"""The register of redesign conditions, read from config/redesign_conditions.yaml.

Every number and every role comes from that file. This module only reads and applies it.
"""
from __future__ import annotations
from pathlib import Path
import yaml

from ..prep.constants import CONFIG_DIR

FILE = "redesign_conditions.yaml"
ROLES = ("block", "unknown", "note", "exists", "gate", "patient", "always")
GATES = ("PROBLEM", "PATTERN", "ALLOWED", "NEEDED")
EPS_H = 1e-9


def validate(reg: dict) -> dict:
    ids = [c["id"] for c in reg["conditions"]]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate condition")
    for c in reg["conditions"]:
        if c["role"] not in ROLES or c["gate"] not in GATES or not c.get("basis") or not c.get("question"):
            raise ValueError(f"{c['id']}: incomplete or unknown role, gate, basis or question")
        if c.get("number") and c["number"] not in reg["numbers"]:
            raise ValueError(f"{c['id']}: unknown number {c['number']!r}")
    if reg["numbers"]["together_minutes"] < 0:
        raise ValueError("together_minutes cannot be negative")
    return reg


def load(d: Path = CONFIG_DIR) -> dict:
    return validate(yaml.safe_load((Path(d) / FILE).read_text()))


def role(reg: dict, cid: str) -> str:
    return next(c["role"] for c in reg["conditions"] if c["id"] == cid)


def stops(reg: dict, cid: str, check: dict) -> bool:
    """Does this pattern check stop a proposal? 'gate' is the earlier, stricter reading and
    is kept so that a user can switch it back on."""
    r = role(reg, cid)
    return not check["ok"] if r == "gate" else not check["exists"] if r == "exists" else False


def in_sequence(reg: dict, first: float, second: float) -> bool:
    """Hours. One after the other, by more than the 'together' limit."""
    return second - first > reg["numbers"]["together_minutes"] / 60 + EPS_H


def together(reg: dict, a: float, b: float) -> bool:
    return abs(a - b) <= reg["numbers"]["together_minutes"] / 60 + EPS_H


def not_in_log(reg: dict, moved) -> list:
    return [{k: n[k] for k in ("activity", "text", "records")} for n in reg.get("not_in_log", []) if set(n["when_target_moves"]) & set(moved)]
