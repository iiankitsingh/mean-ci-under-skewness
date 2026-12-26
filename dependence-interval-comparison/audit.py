"""Independent record-level audit plus exact selected Monte Carlo replay."""
import argparse,collections,csv,math,statistics
from pathlib import Path
import numpy as np
from scipy.stats import norm,t

def audit(out):
    records=collections.defaultdict(dict)
    for r in csv.DictReader((out/"intervals.csv").open()):
        key=(r["distribution"],float(r["phi"]),int(r["n"]),r["method"]); i=int(r["replicate"])
        assert i not in records[key]
        records[key][i]=tuple(float(r[k]) for k in ("true_mean","true_mean_sd","estimate","lower","upper","estimated_se"))
    assert len(records)==66 and sum(map(len,records.values()))==132000
    z=norm.ppf(.975); maxerr=0.
    def eq(a,b):
        nonlocal maxerr
        assert math.isclose(a,b,rel_tol=1e-12,abs_tol=2e-12),(a,b)
        maxerr=max(maxerr,abs(a-b))
    summary={}
    for r in csv.DictReader((out/"summary.csv").open()):
        key=(r["distribution"],float(r["phi"]),int(r["n"]),r["method"]); values=records[key]
        assert sorted(values)==list(range(2000))
        k,phi,n,method=key
        cov=sum((phi**abs(i-j) if k=="gaussian" else math.e*math.expm1(phi**abs(i-j))) for i in range(n) for j in range(n))/n**2
        mu=0 if k=="gaussian" else math.exp(.5)
        true_sd=math.sqrt(cov)
        covers=[]; widths=[]; centers=[]; ses=[]
        for a,b,c,l,h,s in values.values():
            eq(a,mu);eq(b,true_sd);assert math.isfinite(c) and l<=h
            centers.append(c);covers.append(l<=mu<=h);widths.append(h-l)
            if math.isfinite(s): ses.append(s)
            if method=="known_cov_gaussian":
                eq(l,c-z*true_sd);eq(h,c+z*true_sd)
        p=sum(covers)/2000; v=z*z/2000; rad=z*math.sqrt((p*(1-p))/2000+v/(4*2000))/(1+v)
        mid=(p+v/2)/(1+v)
        assert int(r["reps"])==2000 and int(r["covered"])==sum(covers)
        for field,want in (("coverage",p),("mcse",math.sqrt(p*(1-p)/2000)),("wilson_low",mid-rad),("wilson_high",mid+rad),("mean_width",statistics.mean(widths)),("median_width",statistics.median(widths)),("empirical_mean_sd",statistics.stdev(centers)),("true_mean_sd",true_sd)):
            eq(float(r[field]),want)
        if ses:eq(float(r["mean_estimated_se"]),statistics.mean(ses))
        else:assert r["mean_estimated_se"]==""
        summary[key]=covers
    assert len(summary)==66
    count=0
    for r in csv.DictReader((out/"paired.csv").open()):
        key=(r["distribution"],float(r["phi"]),int(r["n"]),r["method"])
        d=[int(a)-int(b) for a,b in zip(summary[key],summary[key[:3]+("iid_t",)])]
        eq(float(r["coverage_minus_iid"]),statistics.mean(d)); eq(float(r["paired_mcse"]),statistics.stdev(d)/math.sqrt(2000))
        assert int(r["gains"])==d.count(1) and int(r["losses"])==d.count(-1);count+=1
    assert count==54
    # Independent replay: first and last replicate in each of six latent scenarios.
    # Use independently coded recurrence, direct indexing of every circular block,
    # and explicit covariance matrix for the Bartlett estimator.
    exact=0
    for (phi,n),seed in zip(((p,n) for p in (0.,.5,.9) for n in (60,240)),np.random.SeedSequence(2026122707).spawn(6)):
        sample,short,long=map(np.random.default_rng,seed.spawn(3))
        L=math.ceil(n**(1/3)); lens=(L,L*2)
        for first in range(0,2000,100):
            innovations=sample.normal(size=(100,n))
            starts=[rng.integers(0,n,size=(100,499,math.ceil(n/l))) for rng,l in zip((short,long),lens)]
            if first not in (0,1900): continue
            i=0 if first==0 else 99; x=innovations[i].copy()
            for j in range(1,n):x[j]=phi*x[j-1]+math.sqrt(1-phi**2)*x[j]
            for kind,row in (("gaussian",x),("lognormal",np.exp(x))):
                mu=statistics.mean(row); iid=statistics.stdev(row)/math.sqrt(n); key=(kind,phi,n)
                candidates={"iid_t":(mu-t.ppf(.975,n-1)*iid,mu+t.ppf(.975,n-1)*iid,iid)}
                for l,s in zip(lens,starts):
                    centered=row-mu
                    w=np.maximum(0,1-np.abs(np.arange(n)[:,None]-np.arange(n)[None,:])/l)
                    sd=math.sqrt(max(0,float(centered@w@centered)/(n*(n-1))))
                    candidates[f"hac_L{l}"]=(mu-z*sd,mu+z*sd,sd)
                    boot=[]
                    for draws in s[i]:
                        inds=[(int(st)+j)%n for st in draws for j in range(l)][:n]
                        boot.append(statistics.mean(row[inds]))
                    boot.sort(); qq=[]
                    for p in (.025,.975):
                        a=p*(len(boot)-1); f=math.floor(a)
                        qq.append(boot[f]+(a-f)*(boot[min(f+1,len(boot)-1)]-boot[f]))
                    candidates[f"cbb_L{l}"]=(*qq,math.nan)
                if kind=="gaussian":
                    s=math.sqrt(sum(phi**abs(i-j) for i in range(n) for j in range(n)))/n
                    candidates["known_cov_gaussian"]=(mu-z*s,mu+z*s,s)
                for method,(lo,hi,se) in candidates.items():
                    rec=records[key+(method,)][first+i];eq(rec[2],mu);eq(rec[3],lo);eq(rec[4],hi)
                    if math.isfinite(se):eq(rec[5],se)
                    else:assert math.isnan(rec[5])
                    exact+=1
    assert exact==132
    (out/"audit.txt").write_text(f"132000 raw intervals, 66 summaries, 54 paired differences, 132 independently regenerated intervals; max numerical discrepancy {maxerr:.3g}.\n")
    print((out/"audit.txt").read_text())

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("results"));a=p.parse_args();audit(a.out)
