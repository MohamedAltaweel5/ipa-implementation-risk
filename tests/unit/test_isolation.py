"""The legacy package and published outputs are frozen; the new engine does not use them."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def digest(paths):
    return {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def test_legacy_code_and_published_outputs_are_unchanged():
    want = json.loads((ROOT / "tests/fixtures/legacy_hashes.json").read_text())
    got = digest([ROOT / k for k in want if not k.startswith("outputs/")] + [p for p in ROOT.glob("outputs/**/*") if p.is_file()])
    assert got == want
    assert {p.relative_to(ROOT).as_posix() for p in ROOT.glob("src/phase3_simulation/*.py")} <= set(want)


def names(tree):
    for n in ast.walk(tree):
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            yield from [getattr(n, "module", None) or ""] + [a.name for a in n.names]


NEW_PHASE2 = ("evidence", "deviations", "generate", "constraints", "prioritise", "artifact", "pipeline", "conditions")


def test_phase2_never_imports_or_reads_phase3():
    for f in NEW_PHASE2:
        t = (ROOT / f"src/phase2_diagnosis/{f}.py").read_text()
        assert not any("phase3" in x for x in names(ast.parse(t))), f
        assert "runs/" not in t and "outputs/" not in t, f


def test_generation_knows_no_activity_candidate_or_scenario():
    """What it proposes can only come from its input."""
    import re
    for f in NEW_PHASE2:
        s = (ROOT / f"src/phase2_diagnosis/{f}.py").read_text()
        assert not re.search(r"Lactic|Antibiotic|IV Liquid|Triage\b(?<!triage)|InfectionSuspected|\bC[1-4]\b|\bS[01]\b", s), f


def test_phase3_defines_no_candidate():
    import re
    for f in ROOT.glob("src/phase3_des/*.py"):
        assert not re.search(r"""["']C[1-4]["']""", f.read_text()), f


def test_new_package_does_not_import_the_legacy_one():
    for f in ROOT.glob("src/phase3_des/*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                names = [getattr(n, "module", None) or ""] + [a.name for a in n.names]
                assert not any("phase3_simulation" in x or "legacy_comparison" in x for x in names), f
