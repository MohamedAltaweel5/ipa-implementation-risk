"""Which choices decide the Phase II result? Configuration is changed in memory only.
No Phase III run is involved."""
import copy, json
from common import new_run, save
from p2_generate import submitted
from src.phase1_discovery.discover import discover_sound_net
from src.phase1_discovery.views import bottleneck_summary
from src.phase2_diagnosis import generate, pipeline
from src.phase2_diagnosis.evidence import collect
from src.prep.load import load_event_log
from src.prep.scope import scope_er_core

L, A, F = "LacticAcid", "IV Antibiotics", "IV Liquid"
sc = scope_er_core(load_event_log())
ev = collect(sc, *discover_sound_net(sc), bottleneck_summary(sc)["all_edges"])
sub = submitted(); out = {}


def look(name, cfg=None, stratum=30, majority=0.5):
    old = generate.MIN_STRATUM, generate.MAJORITY
    generate.MIN_STRATUM, generate.MAJORITY = stratum, majority
    try:
        art = pipeline.run(ev, cfg or pipeline.load_config(), submitted=sub)
    finally:
        generate.MIN_STRATUM, generate.MAJORITY = old
    by = {c["candidate_name"]: c for c in art["candidates"]}
    fa = by.get(f"parallelism[{F} -> {A}]")
    out[name] = {"generated": art["counts"]["generated"], "by_status": art["counts"]["by_status"],
                 **{k: f"{'generated' if by[k]['origin'] == 'generated' else 'NOT generated'}, {by[k]['filtering_status']}" for k in ("C1", "C2", "C3", "C4")},
                 "parallelism fluids -> antibiotics": fa and fa["filtering_status"]}


def cfg(f):
    c = copy.deepcopy(pipeline.load_config()); f(c); return c


def drop_s1(c): c["dependencies"]["arcs"] = [a for a in c["dependencies"]["arcs"] if a["grade"] != "H"]
def g14_no(c): c["rules"]["relationships"] = [r for r in c["rules"]["relationships"] if r["id"] != "G14"]
def g14_yes(c): next(r for r in c["rules"]["relationships"] if r["id"] == "G14")["maps_directly"] = True
def declare_fa(c): c["dependencies"]["arcs"].append({"before": F, "after": A, "grade": "H", "scenario": ["S1"]})
def move_to_fa(c): drop_s1(c); declare_fa(c)


look("as committed"); look("S1 deleted", cfg(drop_s1)); look("G14 does not cover lactate", cfg(g14_no)); look("G14 covers lactate", cfg(g14_yes))
look("same kind of scenario declared for fluids -> antibiotics as well", cfg(declare_fa)); look("scenario declared for fluids -> antibiotics instead", cfg(move_to_fa))
for s in (1, 7, 8, 10, 50, 100): look(f"minimum group {s}", stratum=s)
for m in (.6, .7, .8, .85, .9): look(f"majority {m}", majority=m)
d = new_run("p2_sensitivity", {"changes": list(out)}); save(d, "sensitivity.json", out)
for k, v in out.items(): print(f"{k:66s}", json.dumps(v))
print(d)
