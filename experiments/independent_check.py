"""Recompute the headline numbers from the raw XML with the standard library only.
Imports nothing from this project, pm4py or pandas."""
import sys, xml.etree.ElementTree as ET
from datetime import datetime
R, T, S, L, F, A = "ER Registration", "ER Triage", "ER Sepsis Triage", "LacticAcid", "IV Liquid", "IV Antibiotics"
cases, n = {}, 0
tag = lambda e: e.tag.split("}")[-1]
for tr in (e for e in ET.parse(sys.argv[1]).getroot() if tag(e) == "trace"):
    cid = next(c.get("value") for c in tr if c.get("key") == "concept:name"); ev = []
    for e in (c for c in tr if tag(c) == "event"):
        d = {c.get("key"): c.get("value") for c in e}
        ev.append((datetime.fromisoformat(d["time:timestamp"]).timestamp(), len(ev), d["concept:name"], d)); n += 1
    cases[cid] = sorted(ev, key=lambda x: x[:2])
print("cases", len(cases), "events", n)
core, prim, don, tgt = (R, T, S, L, F, A), [], {}, []
for c, ev in cases.items():
    adm = min([t for t, _, a, _ in ev if a.startswith("Admission")], default=float("inf"))
    w = [(t, a) for t, _, a, _ in ev if t < adm and a in core]; f = {}
    for t, a in w: f.setdefault(a, t)
    if A not in f or f[A] < f[R]: continue
    prim.append((c, f))
    for (t1, a1), (t2, a2) in zip(w, w[1:]):
        if a1 == S and a2 == A: don[c] = t2 - t1
h = lambda k, o: sum(f[A] - f[o] <= k * 3600 for _, f in prim)
print("primary", len(prim), "1h/3h R", h(1, R), h(3, R), "1h/3h S", h(1, S), h(3, S), "donors", len(don))
tp0 = tp1 = fl = 0.0
for c, f in prim:
    if L in f and f[L] < f[A]:
        fl += 1; s = max(f[S], f[T]) if f.get(T, 9e99) <= f[A] else f[S]; own = f[A] - max(s, f[L])
        tp0 += s + own - f[R] <= 3600
        d = [v for k, v in don.items() if k != c]; tp1 += sum(s + v - f[R] <= 3600 for v in d) / len(d)
    else:
        m = f[A] - f[R] <= 3600; tp0 += m; tp1 += m
print("lactate first", int(fl), "TP0 %.4f TP1 %.4f" % (100 * tp0 / len(prim), 100 * tp1 / len(prim)))
same = tot = 0; lo, hi = [], []
for c, ev in cases.items():
    l = [(t, d) for t, _, a, d in ev if a == L]
    if l:
        tot += 1; same += any(a == "CRP" and t == l[0][0] for t, _, a, _ in ev)
for c, f in prim:
    if L in f and f[L] < f[A]:
        v = next((float(d["LacticAcid"]) for _, _, a, d in cases[c] if a == L and "LacticAcid" in d), None)
        if v is not None: (hi if v > 2 else lo).append((f[A] - max(f[S], f.get(T, 0) if f.get(T, 9e99) <= f[A] else 0, f[L])) / 60)
med = lambda x: (sorted(x)[(len(x) - 1) // 2] + sorted(x)[len(x) // 2]) / 2
print("same stamp as CRP %.4f" % (same / tot), "lag >2: %d %.2f  <=2: %d %.2f" % (len(hi), med(hi), len(lo), med(lo)))
