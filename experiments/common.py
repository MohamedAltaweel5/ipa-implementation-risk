"""Run folders. Nothing is ever overwritten."""
from __future__ import annotations
import hashlib, json, platform, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def new_run(exp: str, config: dict, uses_log=True) -> Path:
    import numpy, pandas, scipy
    from src.phase3_des.dataset import LOG_SHA256
    cfg = json.dumps(config, sort_keys=True, default=str)
    dirty = [l for l in git("status", "--porcelain").splitlines() if not l[3:].startswith("runs/")]
    d = ROOT / "runs" / (f"{exp}_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{git('rev-parse', '--short', 'HEAD')}"
                         f"_{hashlib.sha256(cfg.encode()).hexdigest()[:8]}")
    d.mkdir(parents=True, exist_ok=False)
    (d / "manifest.json").write_text(json.dumps({
        "experiment": exp, "config": config, "commit": git("rev-parse", "HEAD"), "clean_tree": not dirty,
        "uncommitted": dirty, "command": " ".join(sys.argv), "started_utc": datetime.now(timezone.utc).isoformat(),
        "log_sha256": LOG_SHA256 if uses_log else None,
        "config_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "config").glob("*.yaml"))},
        "versions": {"python": platform.python_version(), "numpy": numpy.__version__,
                     "pandas": pandas.__version__, "scipy": scipy.__version__}}, indent=1, default=str))
    return d


def save(d: Path, name: str, obj):
    (d / name).write_text(json.dumps(obj, indent=1, default=float))


def load_patients(window=True):
    from src.phase3_des import dataset
    return dataset.patients(dataset.read_log(), window)
