"""Paired finite-resample simulation of confidence intervals for a mean."""
import argparse,csv,math
from pathlib import Path
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import t
SEED=2026122702
REPS,B=2000,999
METHODS=("student_t","percentile","basic","bootstrap_t","bca")
POPULATIONS={"normal":(1,0.),"lognormal":(2,math.exp(.5))}
SIZES=(10,30,100)

def compute(x,ind):
    n=len(x);B=len(ind);m=float(x.mean());se=float(x.std(ddof=1)/math.sqrt(n))
    means=x[ind].mean(axis=1);ses=x[ind].std(axis=1,ddof=1)/math.sqrt(n)
    qlo,qhi=np.quantile(means,[.025,.975],method="linear")
    h=float(t.ppf(.975,n-1)*se)
    out={"student_t":(m-h,m+h),"percentile":(qlo,qhi),"basic":(2*m-qhi,2*m-qlo)}
    valid=(ses>0)&np.isfinite(ses)
    tv=(means[valid]-m)/ses[valid]
    valid_t=tv[np.isfinite(tv)]
    dropped=B-len(valid_t)
    out["bootstrap_t"]=(math.nan,math.nan)
    if se>0 and len(valid_t)>=math.ceil(.9*B):
        l,u=np.quantile(valid_t,[.025,.975],method="linear")
        out["bootstrap_t"]=(m-u*se,m-l*se)
    # Jackknife influence for the mean is proportional to x_i - mean(x).
    d=x-m;den=6.*np.sum(d*d)**1.5
    rank=(np.count_nonzero(means<m)+.5*np.count_nonzero(means==m))/B
    clipped=float(np.clip(rank,.5/B,1-.5/B));z0=ndtri(clipped)
    out["bca"]=(math.nan,math.nan)
    if den>0:
        acc=np.sum(d**3)/den;z=z0+ndtri(np.array([.025,.975]));div=1-acc*z
        if np.all(div>0):
            p=ndtr(z0+z/div)
            if np.all(np.isfinite(p)) and 0<=p[0]<=p[1]<=1:
                out["bca"]=tuple(np.quantile(means,p,method="linear"))
    return out,dropped,int(clipped!=rank)

def scenario(pop,n,reps,B,seed):
    pcode,truth=POPULATIONS[pop];s,r=np.random.SeedSequence([seed,pcode,n]).spawn(2)
    rng=np.random.default_rng(s);brng=np.random.default_rng(r)
    samples=rng.standard_normal((reps,n));samples=np.exp(samples) if pop=="lognormal" else samples
    rows=[]
    for i,x in enumerate(samples):
        ind=brng.integers(0,n,size=(B,n),dtype=np.int64)
        intervals,dropped,clipped=compute(x,ind)
        for method,(lo,hi) in intervals.items():
            valid=bool(np.isfinite(lo) and np.isfinite(hi) and lo<=hi)
            rows.append((pop,n,i,method,truth,lo if valid else "",hi if valid else "",int(valid),int(valid and lo<=truth<=hi),int(valid and hi<truth),int(valid and lo>truth),dropped if method=="bootstrap_t" else "",clipped if method=="bca" else ""))
    return rows

def write(path,header,rows):
    with path.open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(header);w.writerows(rows)
def build(out,reps=REPS,B=B,seed=SEED):
    out.mkdir(parents=True,exist_ok=True);allrows=[];summary=[];paired=[]
    for pop in POPULATIONS:
        for n in SIZES:
            rows=scenario(pop,n,reps,B,seed);allrows+=rows
            group={m:[r for r in rows if r[3]==m] for m in METHODS}
            baseline=np.asarray([r[8] for r in group["student_t"]],dtype=float)
            for method,g in group.items():
                hits=np.asarray([r[8] for r in g],dtype=float);p=float(hits.mean())
                lengths=[r[6]-r[5] for r in g if r[7]]
                summary.append((pop,n,method,reps,sum(r[7] for r in g),int(hits.sum()),p,math.sqrt(p*(1-p)/reps),np.mean(lengths),np.median(lengths),sum(r[9] for r in g),sum(r[10] for r in g),sum(r[11] or 0 for r in g),sum(r[12] or 0 for r in g)))
                d=hits-baseline;md=float(d.mean());se=float(d.std(ddof=1)/math.sqrt(reps))
                paired.append((pop,n,method,md,se,md-1.96*se,md+1.96*se,int((d>0).sum()),int((d<0).sum())))
    write(out/"intervals.csv",["population","n","replicate","method","true_mean","lower","upper","valid","covered","below_truth","above_truth","dropped_t_draws","clipped_bca_rank"],allrows)
    write(out/"summary.csv",["population","n","method","reps","valid","covered","coverage","mcse","mean_length","median_length","below_truth","above_truth","dropped_t_draws","clipped_bca_ranks"],summary)
    write(out/"paired.csv",["population","n","method","difference_vs_t","paired_mcse","mc95_lower","mc95_upper","gains","losses"],paired)
    print(f"{len(allrows)} interval records; {len(summary)} summaries; {len(paired)} paired contrasts")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);p.add_argument("--reps",type=int,default=REPS);p.add_argument("--resamples",type=int,default=B);p.add_argument("--seed",type=int,default=SEED);a=p.parse_args();build(a.out,a.reps,a.resamples,a.seed)
