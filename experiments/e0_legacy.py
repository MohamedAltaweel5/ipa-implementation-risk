"""E0: run the frozen pipeline from `main` in a separate copy and compare every output."""
import hashlib, re, shutil, subprocess, sys, tempfile
from pathlib import Path
from common import ROOT, new_run, save

d = new_run("e0_legacy", {"ref": "main"}); sha = lambda b: hashlib.sha256(b).hexdigest()
with tempfile.TemporaryDirectory() as t:
    t = Path(t)
    tar = subprocess.run(["git", "archive", "main"], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(t)], input=tar, check=True)
    old = {p.relative_to(t).as_posix(): p.read_bytes() for p in (t / "outputs").rglob("*") if p.is_file()}
    (t / "data").mkdir(); shutil.copy(ROOT / "data/Sepsis_Cases_-_Event_Log.xes", t / "data")
    r = subprocess.run([sys.executable, "run_pipeline.py"], cwd=t, capture_output=True, text=True)
    tests = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=t, capture_output=True, text=True).stdout.strip().splitlines()[-1]
    new = {k: (t / k).read_bytes() for k in old}
    import numpy as np, pm4py
    from PIL import Image
    import io
    def px(b): return np.asarray(Image.open(io.BytesIO(b)).convert("L"), float)
    out = {}
    for k in sorted(old):
        o = {"identical_bytes": old[k] == new[k]}
        if k.endswith(".png") and not o["identical_bytes"]:
            a, b = px(old[k]), px(new[k]); o["same_size"] = a.shape == b.shape
            o["pixels_different_pct"] = float((abs(a - b) > 20).mean() * 100) if a.shape == b.shape else None
        if k.endswith(".pnml") and not o["identical_bytes"]:
            def sig(x):
                f = t / "tmp.pnml"; f.write_bytes(x); n, _, _ = pm4py.read_pnml(str(f)); lab = lambda q: q.label or "tau"
                return sorted((tuple(sorted(lab(a.source) for a in p.in_arcs)), tuple(sorted(lab(a.target) for a in p.out_arcs))) for p in n.places)
            o["same_net_structure"] = sig(old[k]) == sig(new[k])
        out[k] = o
res = {"exit_code": r.returncode, "legacy_tests": tests, "results_json_sha256": sha(new["outputs/results.json"]), "files": out}
save(d, "comparison.json", res); print(res["legacy_tests"], res["results_json_sha256"][:12], {k.split("/")[-1]: v for k, v in out.items()}); print(d)
