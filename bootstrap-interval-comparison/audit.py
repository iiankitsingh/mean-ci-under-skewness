"""Recalculate summary and paired results independently from CSV records."""
import csv,math,statistics as st,sys
from collections import defaultdict
from pathlib import Path
def read(p):
    with p.open(newline="") as f:return list(csv.DictReader(f))
def eq(a,b):
    assert math.isclose(float(a),float(b),abs_tol=1e-11,rel_tol=1e-11),(a,b)
def audit(path):
    allrows=read(path/"intervals.csv");groups=defaultdict(dict)
    for r in allrows:
        key=(r["population"],r["n"],r["method"])
        i=int(r["replicate"]);assert i not in groups[key]
        groups[key][i]=r
    assert len(groups)==30 and len(allrows)==60000
    summary=read(path/"summary.csv");paired=read(path/"paired.csv")
    assert len(summary)==len(paired)==30
    assert {tuple(r[x] for x in ("population","n","method")) for r in summary}==set(groups)
    assert {tuple(r[x] for x in ("population","n","method")) for r in paired}==set(groups)
    for s in summary:
        key=tuple(s[x] for x in ("population","n","method"));g=groups[key];assert set(g)==set(range(2000))
        valid=[];hits=[];low=0;high=0
        for r in g.values():
            truth=float(r["true_mean"])
            eq(truth,0 if key[0]=="normal" else math.exp(.5))
            if int(r["valid"]):
                l,u=float(r["lower"]),float(r["upper"]);assert math.isfinite(l) and math.isfinite(u) and l<=u
                valid.append(u-l);hits.append(int(l<=truth<=u));low+=int(u<truth);high+=int(l>truth)
                assert hits[-1]==int(r["covered"]) and int(r["below_truth"])==int(u<truth) and int(r["above_truth"])==int(l>truth)
            else:
                assert r["lower"]==r["upper"]=="";assert int(r["covered"])==int(r["below_truth"])==int(r["above_truth"])==0
                hits.append(0)
        n=len(hits);p=sum(hits)/n
        for k,v in dict(reps=n,valid=len(valid),covered=sum(hits),coverage=p,mcse=math.sqrt(p*(1-p)/n),mean_length=st.mean(valid),median_length=st.median(valid),below_truth=low,above_truth=high,dropped_t_draws=sum(int(r["dropped_t_draws"] or 0) for r in g.values()),clipped_bca_ranks=sum(int(r["clipped_bca_rank"] or 0) for r in g.values())).items():eq(s[k],v)
    for s in paired:
        key=tuple(s[x] for x in ("population","n","method"));g=groups[key];base=groups[key[:2]+("student_t",)]
        d=[int(g[i]["covered"])-int(base[i]["covered"]) for i in g];mean=st.mean(d);se=st.stdev(d)/math.sqrt(len(d))
        for k,v in dict(difference_vs_t=mean,paired_mcse=se,mc95_lower=mean-1.96*se,mc95_upper=mean+1.96*se,gains=sum(v==1 for v in d),losses=sum(v==-1 for v in d)).items():eq(s[k],v)
    print("Independently verified 60,000 interval records, 30 coverage summaries and 30 paired comparisons.")
if __name__=="__main__":audit(Path(sys.argv[1]))
