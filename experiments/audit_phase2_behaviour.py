"""K0 audit: what the submitted Phase II code does when a pattern is absent, when nothing
deviates, and when a transformation is unsafe or meaningless. Reads only; changes nothing."""
import copy, sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore"); sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.prep.load import load_event_log
from src.prep.scope import scope_er_core
from src.phase2_diagnosis.detect import detect_all
from src.phase2_diagnosis.heuristics import generate_candidates,CATALOGUE
from src.phase2_diagnosis.filter import filter_candidates,check_candidate,load_rules
from src.phase2_diagnosis.score import score_and_rank,load_goals
df=load_event_log();sc=scope_er_core(df);A,C,T="concept:name","case:concept:name","time:timestamp"
def run(n,d,s):
    g=generate_candidates(s,detect_all(d));f=filter_candidates(copy.deepcopy(g["candidates"]))
    print(n,"->",len(g["candidates"]),"generated,",f["n_permitted"],"permitted,",[(c["candidate_id"][:2],c["affected_cases"]) for c in g["candidates"]],"unmatched",g["unmatched_heuristics"]);return f
f=run("real log",df,sc)
# 1 remove the pattern: keep only patients in whom lactate never precedes antibiotics
ft=sc.groupby([C,A])[T].min().unstack();bad=ft.index[(ft["LacticAcid"]<ft["IV Antibiotics"])]
try: run("log with NO lactate-first patient",df[~df[C].isin(bad)],sc[~sc[C].isin(bad)])
except Exception as e: print("no lactate-first:",repr(e))
# 2 no deviation at all: everybody treated at registration+1min
d2=df[df[C].isin(ft.index[(ft["IV Antibiotics"]-ft["ER Registration"]).dt.total_seconds().between(0,3600)])];r=detect_all(d2)["provisions"][0]
print("antibiotics deviations in subset:",r["deviation_n"]);run("log with NO late antibiotics",d2,sc[sc[C].isin(d2[C])])
# 3 filter holes
R=load_rules()
for t in ({"type":"eliminate","activity":"ER Sepsis Triage"},{"type":"eliminate","activity":"ER Triage"},{"type":"parallelize","activities":["ER Sepsis Triage","IV Antibiotics"]},{"type":"reorder","move":"IV Antibiotics","before":"ER Sepsis Triage"},{"type":"nonsense"}):
    c=check_candidate({"candidate_id":"X","transform":t},R);print("filter",t,"permitted" if c["permitted"] else "rejected "+str([v["rule_id"] for v in c["violated_rules"]]))
# 4 scoring: declared vs effective reach; and after excluding C4
per=f["permitted"]
def show(n,cs):
    r=score_and_rank(cs);print(n,[(x["candidate_id"][:2],x["score"]) for x in r["ranking"]],{k:[i[:2] for i in v] for k,v in r["sensitivity"].items()})
show("published",per)
e=copy.deepcopy(per)
for c in e:
    if c["candidate_id"].startswith("C2"):c["affected_cases"]=649
show("C2 reach 649",e);show("C2 649, without C4",[c for c in e if not c["candidate_id"].startswith("C4")])
