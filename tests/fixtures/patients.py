"""Hand-written patients. Times are minutes from registration, converted to hours."""
from src.phase3_des.process import Event, Patient


def patient(cid, events, index=0, **attrs):
    """events: string such as 'R0 T5 S10 L20 A50'."""
    occ, ev = {}, []
    for tok in events.split():
        c, m = tok[0], float(tok[1:])
        occ[c] = occ.get(c, 0) + 1
        ev.append(Event(c, occ[c], m / 60))
    base = {"InfectionSuspected": True}
    base.update(attrs)
    return Patient(cid, tuple(ev), base, index)


def mins(x):
    return None if x is None else round(x * 60, 6)


def donors(n=40, lag=10):
    """n patients given antibiotics `lag` minutes after sepsis triage, lactate later."""
    return [patient(f"D{i}", f"R0 T5 S10 A{10 + lag} L{30 + lag}", index=1000 + i) for i in range(n)]
