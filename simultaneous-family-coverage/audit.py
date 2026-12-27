"""Independent sufficient-statistic and t-CDF reconstruction of every aggregate."""
import argparse
import csv
import math
from pathlib import Path
import numpy as np
from scipy.special import stdtr


def cutoff(alpha):
    low,high=0.,20.
    for _ in range(80):
        mid=(low+high)/2
        if stdtr(29,-mid)>alpha/2: low=mid
        else: high=mid
    return (low+high)/2


def expected_row(x,cut):
    total=np.sum(x,axis=1); total_sq=np.sum(x*x,axis=1)
    denom=30*total_sq-total*total
    stat=np.abs(total)*math.sqrt(29)/np.sqrt(denom)
    se=np.sqrt(denom/(30*30*29))
    return stat<=cut, 2*se*cut


def close(actual,expected,label):
    if expected is None:
        assert actual=="",label
    elif type(expected) is int:
        assert int(actual)==expected and actual==str(expected),label
    else:
        assert math.isclose(float(actual),expected,abs_tol=2e-10,rel_tol=2e-10),(label,actual,expected)


def read(path,fields,key_fields):
    with path.open(newline="",encoding="utf-8") as f:
        r=csv.DictReader(f);assert r.fieldnames==fields;rows=list(r)
    index={tuple(row[k] for k in key_fields):row for row in rows}
    assert len(index)==len(rows)==27
    return index


def verify(out):
    out=Path(out)
    summary=read(out/"summary.csv","m rho method n repetitions alpha_m t_critical family_successes family_coverage family_mcse mc95_lower mc95_upper marginal_successes marginal_coverage mean_interval_width independent_exact independent_z".split(),("m","rho","method"))
    paired=read(out/"paired.csv","m rho contrast repetitions gains losses ties coverage_difference paired_mcse mc95_lower mc95_upper".split(),("m","rho","contrast"))
    family_datasets=0; outcomes=0; checks=0; independence=0
    methods=("ordinary","bonferroni","sidak")
    for m in (2,5,10):
        alpha=[.05,.05/m,1-.95**(1/m)]
        cuts=[cutoff(a) for a in alpha]
        for rho_code in (0,5,9):
            rho=rho_code/10; label=(str(m),format(rho,"g"))
            a,b=np.random.SeedSequence([20261227,m,rho_code]).spawn(2)
            common=np.random.Generator(np.random.PCG64(a));noise=np.random.Generator(np.random.PCG64(b))
            family=[0,0,0]; marginal=[0,0,0]; widths=[[],[],[]]; discordants=[[0,0,0] for _ in range(3)]
            comparisons=((1,0),(2,0),(1,2))
            for _ in range(40):
                factor=common.standard_normal((500,30,1));resid=noise.standard_normal((500,30,m))
                x=np.sqrt(rho)*factor+np.sqrt(1-rho)*resid
                covered=[]
                for j,cut in enumerate(cuts):
                    flags,w=expected_row(x,cut)
                    fam=np.count_nonzero(flags,axis=1)==m
                    family[j]+=int(fam.sum());marginal[j]+=int(flags.sum());widths[j].append(math.fsum(w.ravel()))
                    covered.append(fam.astype(np.int8));outcomes+=flags.size;family_datasets+=len(fam)
                for j,(a,b) in enumerate(comparisons):
                    delta=covered[a]-covered[b]
                    for i,k in enumerate((-1,0,1)): discordants[j][i]+=int(np.count_nonzero(delta==k))
            for j,name in enumerate(methods):
                row=summary.pop((*label,name));p=family[j]/20000;se=math.sqrt(p*(1-p)/20000)
                ref=(1-alpha[j])**m if rho_code==0 else None
                z=(p-ref)/math.sqrt(ref*(1-ref)/20000) if ref is not None else None
                if z is not None: assert abs(z)<=5;independence+=1
                want=dict(n=30,repetitions=20000,alpha_m=alpha[j],t_critical=cuts[j],family_successes=family[j],family_coverage=p,family_mcse=se,mc95_lower=max(0,p-1.96*se),mc95_upper=min(1,p+1.96*se),marginal_successes=marginal[j],marginal_coverage=marginal[j]/(20000*m),mean_interval_width=math.fsum(widths[j])/(20000*m),independent_exact=ref,independent_z=z)
                for k,v in want.items():close(row[k],v,(*label,name,k));checks+=1
            for j,(a,b) in enumerate(comparisons):
                name=methods[a]+"_minus_"+methods[b];row=paired.pop((*label,name));l,t,g=discordants[j];d=(g-l)/20000
                # Independent frequency-weighted squared deviations of paired differences.
                se=math.sqrt((l*(-1-d)**2+t*d*d+g*(1-d)**2)/(19999*20000))
                want=dict(repetitions=20000,gains=g,losses=l,ties=t,coverage_difference=d,paired_mcse=se,mc95_lower=max(-1,d-1.96*se),mc95_upper=min(1,d+1.96*se))
                for k,v in want.items():close(row[k],v,(*label,name,k));checks+=1
    assert not summary and not paired and independence==9
    print(f"PASS: {family_datasets} family-method indicators, {outcomes} marginal-method indicators, {checks} aggregate fields, 9 independent-product controls; no raw outputs.")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args();verify(a.out)
