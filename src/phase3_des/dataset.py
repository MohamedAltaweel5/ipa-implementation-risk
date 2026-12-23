"""Load the event log into Patient records. Interval times only; no absolute dates."""
from __future__ import annotations
import hashlib
import warnings
from pathlib import Path
import pandas as pd

from ..prep.constants import CASE, ACT, TS, DATA_XES, ADMISSION_ACTIVITIES
from .process import CODE, R, A, Event, Patient

LOG_SHA256 = "b501d2063678b9471e3cb1be04d961f924ae5be6ecc8154701bb57a24c7ae0ab"
FLAGS = ["InfectionSuspected", "SIRSCriteria2OrMore", "SIRSCritTachypnea", "SIRSCritHeartRate",
         "SIRSCritTemperature", "SIRSCritLeucos", "DisfuncOrg", "Hypotensie", "Hypoxie",
         "Oligurie", "Infusion", "DiagnosticLacticAcid", "DiagnosticBlood"]


def sha256(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tri(v):
    """True / False / None. A missing value never becomes False."""
    if v is None or (isinstance(v, float) and v != v):
        return None
    s = str(v).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return None


def read_log(path=DATA_XES, check=True) -> pd.DataFrame:
    if check and sha256(path) != LOG_SHA256:
        raise ValueError(f"{path} is not the verified event log")
    import pm4py
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = pm4py.read_xes(str(path))
    df[TS] = pd.to_datetime(df[TS], utc=True)
    df["_row"] = range(len(df))
    return df.sort_values([CASE, TS, "_row"], kind="stable").reset_index(drop=True)


def patients(df: pd.DataFrame, window: bool = True) -> list:
    """All cases. window=True keeps events strictly before the first admission."""
    out = []
    for i, (cid, g) in enumerate(df.groupby(CASE, sort=True)):
        reg = g[g[ACT] == R]
        if len(reg) != 1:
            raise ValueError(f"case {cid}: {len(reg)} registrations")
        t0 = reg[TS].iloc[0]
        adm = g.loc[g[ACT].isin(ADMISSION_ACTIVITIES), TS]
        end = adm.min() if len(adm) else None
        occ, ev = {}, []
        for act, ts in zip(g[ACT], g[TS]):
            if act not in CODE or (window and end is not None and ts >= end):
                continue
            c = CODE[act]
            occ[c] = occ.get(c, 0) + 1
            ev.append(Event(c, occ[c], (ts - t0).total_seconds() / 3600.0))
        row = reg.iloc[0]
        at = {f: tri(row.get(f)) for f in FLAGS}
        age = row.get("Age")
        at["Age"] = None if age is None or age != age else float(age)
        lac = g[(g[ACT] == "LacticAcid") & g["LacticAcid"].notna()]
        at["lactate_value"] = float(lac["LacticAcid"].iloc[0]) if len(lac) else None
        at["abx_anywhere"] = bool((g[ACT] == A).any())
        out.append(Patient(cid, tuple(ev), at, i))
    return out
