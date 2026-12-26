"""Known-truth CI simulation under stationary serial dependence."""
import argparse,csv,math
from pathlib import Path
import numpy as np
from scipy.stats import norm,t
SEED=2026122707
REPS=2000
DRAWS=499
BATCH=100
PHIS=(0.0,0.5,0.9)
NS=(60,240)
Z=float(norm.ppf(.975))

def block_len(n):
    return next(i for i in range(1,n+1) if i**3>=n)

def truth(kind,phi,n):
    cov=np.power(phi,np.arange(n,dtype=int))
    if kind=="lognormal":
        cov=math.e*np.expm1(cov); mu=math.exp(.5)
    else: mu=0.
    var=(n*cov[0]+2*np.dot(np.arange(n-1,0,-1),cov[1:]))/n**2
    return mu,math.sqrt(var)

def stationary(rng,b,n,phi):
    z=rng.normal(size=(b,n)); x=np.empty_like(z)
    x[:,0]=z[:,0]
    scale=math.sqrt(1-phi*phi)
    for i in range(1,n): x[:,i]=phi*x[:,i-1]+scale*z[:,i]
    return x

def hac_se(x,L):
    n=x.shape[1]; y=x-x.mean(axis=1,keepdims=True)
    v=np.sum(y*y,axis=1)/n
    for k in range(1,L):
        v+=2*(1-k/L)*np.sum(y[:,:-k]*y[:,k:],axis=1)/n
    # Bartlett quadratic form nonnegative analytically; floor roundoff only.
    if np.any(v < -1e-10): raise ArithmeticError("negative Bartlett variance")
    return np.sqrt(np.maximum(v,0)/(n-1))

def block_means(x,starts,L):
    n=x.shape[1]
    b=len(x)
    assert starts.shape[0]==b and starts.shape[2]==math.ceil(n/L)
    lengths=np.full(starts.shape[2],L,dtype=int)
    lengths[-1]=n-L*(len(lengths)-1)
    doubled=np.concatenate((x,x),axis=1)
    prefix=np.pad(doubled.cumsum(axis=1),((0,0),(1,0)))
    rows=np.arange(b)[:,None,None]
    totals=prefix[rows,starts+lengths]-prefix[rows,starts]
    return totals.sum(axis=2)/n

def intervals(x,starts_by_L,kind,phi):
    n=x.shape[1]; center=x.mean(axis=1); iid=x.std(axis=1,ddof=1)/math.sqrt(n)
    def centered(se,q): return center-q*se,center+q*se,np.broadcast_to(se,center.shape)
    result={"iid_t":centered(iid,t.ppf(.975,n-1))}
    for L,starts in starts_by_L.items():
        se=hac_se(x,L); result[f"hac_L{L}"]=centered(se,Z)
        boot=block_means(x,starts,L)
        lo,hi=np.quantile(boot,[.025,.975],axis=1,method="linear")
        result[f"cbb_L{L}"]=(lo,hi,np.full(len(x),np.nan))
    if kind=="gaussian": result["known_cov_gaussian"]=centered(truth(kind,phi,n)[1],Z)
    return center,result

def wilson(k,n):
    p=k/n; den=1+Z*Z/n; mid=(p+Z*Z/(2*n))/den
    rad=Z/den*math.sqrt(p*(1-p)/n+Z*Z/(4*n*n))
    return mid-rad,mid+rad

def write_csv(p,rows,columns):
    with p.open("w",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(columns);w.writerows(rows)

def summarize(rows,out):
    groups={}
    for r in rows: groups.setdefault((r[0],r[1],r[2],r[4]),[]).append(r)
    summary=[];paired=[]
    for (kind,phi,n,method),rr in groups.items():
        a=np.asarray([r[5:] for r in rr],dtype=float)
        mu=a[0,0]; true_se=a[0,1]; center,lo,hi,se=a[:,2:].T
        cover=(lo<=mu)&(mu<=hi); k=int(cover.sum()); p=k/len(rr)
        low,high=wilson(k,len(rr)); widths=hi-lo
        summary.append((kind,phi,n,method,len(rr),k,p,math.sqrt(p*(1-p)/len(rr)),low,high,widths.mean(),
                        np.median(widths),center.std(ddof=1),true_se,
                        np.mean(se) if not np.isnan(se).all() else ""))
        if method!="iid_t":
            ref=np.asarray([r[5:] for r in groups[kind,phi,n,"iid_t"]],dtype=float)
            assert [r[3] for r in rr]==[r[3] for r in groups[kind,phi,n,"iid_t"]]
            d=cover.astype(int)-((ref[:,3]<=mu)&(mu<=ref[:,4])).astype(int)
            paired.append((kind,phi,n,method,d.mean(),d.std(ddof=1)/math.sqrt(len(d)),int((d==1).sum()),int((d==-1).sum())))
    write_csv(out/"summary.csv",summary,"distribution,phi,n,method,reps,covered,coverage,mcse,wilson_low,wilson_high,mean_width,median_width,empirical_mean_sd,true_mean_sd,mean_estimated_se".split(","))
    write_csv(out/"paired.csv",paired,"distribution,phi,n,method,coverage_minus_iid,paired_mcse,gains,losses".split(","))

def run(out,reps=REPS,draws=DRAWS):
    out.mkdir(exist_ok=True,parents=True); rows=[]
    scenarios=list((p,n) for p in PHIS for n in NS)
    for (phi,n),seed in zip(scenarios,np.random.SeedSequence(SEED).spawn(len(scenarios))):
        lengths=(block_len(n),2*block_len(n))
        sample,*boots=[np.random.default_rng(s) for s in seed.spawn(3)]
        for first in range(0,reps,BATCH):
            b=min(BATCH,reps-first)
            latent=stationary(sample,b,n,phi)
            starts={L:rng.integers(0,n,size=(b,draws,math.ceil(n/L))) for L,rng in zip(lengths,boots)}
            for kind,x in (("gaussian",latent),("lognormal",np.exp(latent))):
                mu,true_se=truth(kind,phi,n); center,methods=intervals(x,starts,kind,phi)
                for method,(lo,hi,se) in methods.items():
                    for i,(c,l,h,s) in enumerate(zip(center,lo,hi,se)):
                        rows.append((kind,phi,n,first+i,method,mu,true_se,float(c),float(l),float(h),float(s)))
        print(phi,n,"completed",flush=True)
    write_csv(out/"intervals.csv",rows,"distribution,phi,n,replicate,method,true_mean,true_mean_sd,estimate,lower,upper,estimated_se".split(","))
    summarize(rows,out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("results"));p.add_argument("--reps",type=int,default=REPS);p.add_argument("--draws",type=int,default=DRAWS);a=p.parse_args();run(a.out,a.reps,a.draws)
