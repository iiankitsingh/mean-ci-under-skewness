import argparse,csv,json
from pathlib import Path
import numpy as np
from scipy.stats import norm,beta,binom
from scipy.special import betainc
NS=(10,30,100,300);D=100000
GRID=sorted(set(range(0,D+1,100))|{1,10,50,D-1,D-10,D-50})
METHODS=("wald","wilson","clopper_pearson","jeffreys","jeffreys_endpoints")
Z=float(norm.ppf(.975))

def intervals(n):
    k=np.arange(n+1,dtype=float);p=k/n
    se=Z*np.sqrt(p*(1-p)/n)
    wald=np.maximum(0,p-se),np.minimum(1,p+se)
    mid=(p+Z*Z/(2*n))/(1+Z*Z/n)
    rad=Z*np.sqrt(p*(1-p)/n+Z*Z/(4*n*n))/(1+Z*Z/n)
    wlo=np.maximum(0,mid-rad);whi=np.minimum(1,mid+rad);wlo[0]=0;whi[-1]=1
    cp_lo=np.zeros(n+1);cp_hi=np.ones(n+1)
    cp_lo[1:]=beta.ppf(.025,k[1:],n-k[1:]+1)
    cp_hi[:-1]=beta.ppf(.975,k[:-1]+1,n-k[:-1])
    jlo=beta.ppf(.025,k+.5,n-k+.5);jhi=beta.ppf(.975,k+.5,n-k+.5)
    mlo=jlo.copy();mhi=jhi.copy();mlo[0]=0;mhi[-1]=1
    return dict(zip(METHODS,(wald,(wlo,whi),(cp_lo,cp_hi),(jlo,jhi),(mlo,mhi))))

def integer_masses(n,a):
    if a==0:return [D**n]+[0]*n
    if a==D:return [0]*n+[D**n]
    b=D-a;current=b**n;out=[current]
    for k in range(n):
        current,rem=divmod(current*(n-k)*a,(k+1)*b)
        assert rem==0
        out.append(current)
    assert sum(out)==D**n
    return out

def inverted_membership(n,a,weights):
    p=a/D;k=np.arange(n+1,dtype=float);phat=k/n
    wald=(phat-p)**2<=Z*Z*phat*(1-phat)/n
    wilson=(phat-p)**2<=Z*Z*p*(1-p)/n
    cp=[];total=sum(weights);below=0
    for m in weights:
        above=total-below;below+=m
        cp.append(40*above>=total and 40*below>=total)
    cdf=betainc(k+.5,n-k+.5,p)
    j=(cdf>=.025)&(cdf<=.975)
    je=j.copy();je[0]=cdf[0]<=.975;je[-1]=cdf[-1]>=.025
    return dict(zip(METHODS,(wald,wilson,np.array(cp),j,je)))

def row_results(n,a,interval):
    p=a/D;weights=integer_masses(n,a);total=D**n
    pmf=binom.pmf(np.arange(n+1),n,p)
    fw=np.array([m/total for m in weights])
    assert np.max(np.abs(pmf-fw))<1e-10
    inv=inverted_membership(n,a,weights);result={};delta=0.
    for name,(lo,hi) in interval.items():
        mask=(lo<=p)&(p<=hi)
        assert np.array_equal(mask,inv[name]),(n,a,name,np.where(mask!=inv[name])[0].tolist())
        num=sum(m for m,ok in zip(weights,mask) if ok);exact=num/total
        delta=max(delta,abs(exact-float(np.sum(pmf[mask]))))
        result[name]=(exact,float(np.dot(fw,hi-lo)),num)
    assert delta<1e-10
    return result,(weights[0]+weights[-1])/total,delta

def region(a):
    if a in (0,D):return "boundary"
    if a<=1000 or a>=D-1000:return "rare"
    return "interior"
def fmt(v):return f"{v:.12f}"
def write_csv(file,rows):
    with file.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
def run(out):
    out.mkdir(parents=True,exist_ok=True)
    rows=[];summary=[];maximum=0.;symmetry=0.;checks=0
    for n in NS:
        iv=intervals(n);values={}
        for a in GRID:
            result,degenerate,delta=row_results(n,a,iv)
            maximum=max(maximum,delta);checks+=5*(n+1)
            for m,(c,l,num) in result.items():
                values[a,m]=(c,l,num)
                rows.append(dict(n=n,p=fmt(a/D),method=m,coverage=fmt(c),expected_length=fmt(l),prob_all_equal=fmt(degenerate)))
        for a in GRID:
            for m in METHODS:
                c,l,num=values[a,m];c2,l2,num2=values[D-a,m]
                assert num==num2
                symmetry=max(symmetry,abs(l-l2))
                if m=="clopper_pearson":assert num*20>=19*D**n
        for m in METHODS:
            for r in ("all","rare","interior"):
                selected=[(a,values[a,m]) for a in GRID if r=="all" or region(a)==r]
                mn=min(v[2] for a,v in selected)
                summary.append(dict(n=n,method=m,region=r,grid_count=len(selected),min_coverage=fmt(mn/(D**n)),
                    min_first_p=fmt(next(a/D for a,v in selected if v[2]==mn)),
                    below_nominal=sum(v[2]*20<19*D**n for a,v in selected),
                    mean_coverage=fmt(sum(v[0] for a,v in selected)/len(selected)),
                    mean_expected_length=fmt(sum(v[1] for a,v in selected)/len(selected))))
    assert symmetry<1e-10
    write_csv(out/"coverage.csv",rows);write_csv(out/"summary.csv",summary)
    (out/"audit.json").write_text(json.dumps(dict(interval_membership_checks=checks,
        exact_mass_conservation_checks=len(NS)*len(GRID),coverage_checks=len(rows),
        max_absolute_pmf_coverage_delta=maximum,max_absolute_expected_length_symmetry_delta=symmetry,
        numpy=np.__version__,grid_points=len(GRID)),sort_keys=True,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);a=p.parse_args();run(a.out)
