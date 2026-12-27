"""Fixed synthetic family coverage; aggregate only, paired per dataset."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from scipy.stats import t

N=30; REPS=20000; BATCH=500; SEED=20261227
SIZES=(2,5,10); RHO_CODES=(0,5,9)
METHODS=("ordinary","bonferroni","sidak")
CONTRASTS=((1,0),(2,0),(1,2))
SUMMARY_FIELDS=("m","rho","method","n","repetitions","alpha_m","t_critical","family_successes","family_coverage","family_mcse","mc95_lower","mc95_upper","marginal_successes","marginal_coverage","mean_interval_width","independent_exact","independent_z")
PAIRED_FIELDS=("m","rho","contrast","repetitions","gains","losses","ties","coverage_difference","paired_mcse","mc95_lower","mc95_upper")


def alphas(m): return (.05,.05/m,-math.expm1(math.log1p(-.05)/m))

def criticals(m): return t.isf(np.asarray(alphas(m))/2,N-1)

def streams(m,code): return tuple(np.random.default_rng(s) for s in np.random.SeedSequence([SEED,m,code]).spawn(2))

def batches(m,code):
    common,noise=streams(m,code); rho=code/10
    for _ in range(REPS//BATCH):
        yield math.sqrt(rho)*common.standard_normal((BATCH,N,1))+math.sqrt(1-rho)*noise.standard_normal((BATCH,N,m))


def write_csv(path,fields,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(fields)
        for row in rows:w.writerow([format(v,".12g") if isinstance(v,(float,np.floating)) else v for v in row])


def scenario(m,code):
    cuts=criticals(m); family=np.zeros(3,dtype=np.int64); marginal=np.zeros(3,dtype=np.int64)
    width=np.zeros(3); gains=np.zeros(3,dtype=np.int64); losses=gains.copy()
    for x in batches(m,code):
        se=x.std(axis=1,ddof=1)/math.sqrt(N)
        covered=np.abs(x.mean(axis=1))[:,:,None] <= se[:,:,None]*cuts
        all_cover=covered.all(axis=1)
        family+=all_cover.sum(axis=0);marginal+=covered.sum(axis=(0,1))
        width+=np.sum(2*se[:,:,None]*cuts,axis=(0,1))
        for j,(a,b) in enumerate(CONTRASTS):
            gains[j]+=np.count_nonzero(all_cover[:,a]&~all_cover[:,b]);losses[j]+=np.count_nonzero(~all_cover[:,a]&all_cover[:,b])
    summary=[];paired=[]
    for j,(method,alpha) in enumerate(zip(METHODS,alphas(m))):
        p=family[j]/REPS; se=math.sqrt(p*(1-p)/REPS)
        reference=(1-alpha)**m if code==0 else None
        z=(p-reference)/math.sqrt(reference*(1-reference)/REPS) if reference is not None else None
        if z is not None and abs(z)>5: raise ArithmeticError("Independence control outside prespecified five MCSEs")
        summary.append((m,code/10,method,N,REPS,alpha,cuts[j],int(family[j]),p,se,max(0.,p-1.96*se),min(1.,p+1.96*se),int(marginal[j]),marginal[j]/(REPS*m),width[j]/(REPS*m),reference,z))
    for j,(a,b) in enumerate(CONTRASTS):
        g,l=int(gains[j]),int(losses[j]);d=(g-l)/REPS
        se=math.sqrt(max(0,(g+l)-REPS*d*d)/(REPS-1)/REPS)
        paired.append((m,code/10,METHODS[a]+"_minus_"+METHODS[b],REPS,g,l,REPS-g-l,d,se,max(-1.,d-1.96*se),min(1.,d+1.96*se)))
    return summary,paired


def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    summary=[];paired=[]
    for m in SIZES:
        for code in RHO_CODES:
            a,b=scenario(m,code);summary.extend(a);paired.extend(b)
    write_csv(out/"summary.csv",SUMMARY_FIELDS,summary);write_csv(out/"paired.csv",PAIRED_FIELDS,paired)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args();run(a.out)
