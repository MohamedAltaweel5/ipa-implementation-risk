"""The register as Phase II worked until 16 December 2026: numbers stop a proposal, any earlier
timestamp counts as a sequence, and only one link has a declared scenario. Kept to show that
the new code gives the stored result when it is asked the old way."""
import copy
from src.phase2_diagnosis import conditions


def register():
    r = copy.deepcopy(conditions.load())
    r["numbers"]["together_minutes"] = 0
    r["wait_scenarios"]["apply_to_every_link"] = False
    r["not_in_log"] = []
    for c in r["conditions"]:
        if c["id"] in ("LATE", "SEQ", "FREE", "OPTIONAL", "LANES"):
            c["role"] = "gate"
    return r
