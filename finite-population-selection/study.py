import csv,math
from fractions import Fraction as F
from collections import defaultdict
import numpy as np
from scipy.stats import binom,norm
POP=[(0,0,120),(0,1,60),(0,3,45),(0,10,15),(1,1,30),(1,4,90),(1,7,90),(1,10,30)]
N=sum(c for _,_,c in POP)
MU=F(sum(y*c for _,y,c in POP),N); ALPHA=F(1,20); Z=norm.ppf(.975)
DESIGNS=['equal','stratum','outcome','rare_high']; METHODS=['complete','stratified','ht_est','ht_known','ht_cheb','hajek','bounds']
def prob(design,s,y):
    if design=='equal':return F(1,2)
    if design=='stratum':return F(3,4) if s==0 else F(1,4)
    if design=='outcome':return F(3,4) if y<=2 else F(1,2) if y<=6 else F(1,4)
    if design=='rare_high':return F(1,20) if y==10 else F(1,2)
    raise ValueError(design)
def analytic(pop,ps):
    n=sum(c for _,_,c in pop)
    expect=sum(F(c*y,n) for _,y,c in pop)
    var=sum(c*(1-p)*F(y*y,n*n)/p for (_,y,c),p in zip(pop,ps))
    return expect,var
def lattice(pop,ps):
    n=sum(c for _,_,c in pop); weights=[F(y)/p for (_,y,_),p in zip(pop,ps)]
    scale=math.lcm(*(x.denominator for x in weights))
    w=[int(x*scale) for x in weights]; dist=np.array([1.])
    for (_,_,size),p,ww in zip(pop,ps,w):
        if ww==0:continue
        mass=binom.pmf(np.arange(size+1),size,float(p));out=np.zeros(len(dist)+size*ww)
        for k,pr in enumerate(mass):
            if pr:out[k*ww:k*ww+len(dist)]+=pr*dist
        dist=out
    return dist,scale*n
def distribution(pop,ps):
    mu,var=analytic(pop,ps); pmf,den=lattice(pop,ps)
    indices=np.flatnonzero(pmf); vals=indices/den
    mass=math.fsum(pmf); sample_mean=math.fsum(float(x)*float(pmf[i]) for i,x in zip(indices,vals))
    var_check=math.fsum((float(x)-float(mu))**2*float(pmf[i]) for i,x in zip(indices,vals))
    assert abs(mass-1)<1e-12 and abs(sample_mean-float(mu))<1e-10 and abs(var_check-float(var))<1e-10
    norm_cov=math.fsum(float(pmf[i]) for i,x in zip(indices,vals) if abs(float(x)-float(mu))<=Z*math.sqrt(float(var)))
    cheb_cov=math.fsum(float(pmf[i]) for i in indices if (F(int(i),den)-mu)**2<=var/ALPHA)
    return dict(exact_mean=str(mu),exact_variance=str(var),pmf_grid_points=len(pmf),pmf_nonzero=len(indices),pmf_mass=mass,pmf_mean=sample_mean,pmf_variance=var_check,known_normal_coverage=norm_cov,known_chebyshev_coverage=cheb_cov)
def intervals(counts,ps):
    y=np.array([r[1] for r in POP],float); p=np.array(list(map(float,ps))); n=counts.sum(1); sy=counts@y; sy2=counts@(y*y)
    with np.errstate(divide='ignore',invalid='ignore'):
        mean=sy/n; samplevar=np.maximum(0,(sy2-sy*sy/n)/(n-1)); se=np.sqrt((1-n/N)*samplevar/n)
        out={'complete':(mean,mean-Z*se,mean+Z*se)}
        stratmean=np.zeros(len(n)); strata_var=np.zeros(len(n))
        for s in (0,1):
            ids=[i for i,r in enumerate(POP) if r[0]==s]; ns=counts[:,ids].sum(1); sy_s=counts[:,ids]@y[ids]; sy2_s=counts[:,ids]@(y[ids]**2); nh=sum(POP[i][2] for i in ids)
            var_s=np.maximum(0,(sy2_s-sy_s*sy_s/ns)/(ns-1))
            stratmean+=nh/N*sy_s/ns;strata_var+=(nh/N)**2*(1-ns/nh)*var_s/ns
        out['stratified']=(stratmean,stratmean-Z*np.sqrt(strata_var),stratmean+Z*np.sqrt(strata_var))
        ht=(counts@(y/p))/N; htvar=(counts@((1-p)*y*y/(p*p)))/(N*N)
        out['ht_est']=(ht,ht-Z*np.sqrt(htvar),ht+Z*np.sqrt(htvar))
        _,var=analytic(POP,ps); se_known=math.sqrt(float(var))
        out['ht_known']=(ht,ht-Z*se_known,ht+Z*se_known)
        cheb=math.sqrt(float(var/ALPHA));out['ht_cheb']=(ht,ht-cheb,ht+cheb)
        w=counts@(1/p);h=(counts@(y/p))/w
        hv=((counts*((1-p)/(p*p))*(y[None,:]-h[:,None])**2).sum(1))/(w*w)
        out['hajek']=(h,h-Z*np.sqrt(hv),h+Z*np.sqrt(hv))
        out['bounds']=(None,sy/N,(sy+(N-n)*10)/N)
    return out
def save(name,rows):
    with open(name,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    raw=[];summary=[];theory=[]
    for design,seed in zip(DESIGNS,np.random.SeedSequence(17823).spawn(len(DESIGNS))):
        ps=[prob(design,s,y) for s,y,_ in POP]; sizes=[c for _,_,c in POP]
        counts=np.random.default_rng(seed).binomial(sizes,list(map(float,ps)),size=(10000,len(POP)))
        for i,cc in enumerate(counts):raw.append(dict(design=design,replicate=i,**{f'c{j}':int(v) for j,v in enumerate(cc)}))
        a=distribution(POP,ps);theory.append(dict(design=design,**a))
        for method,(point,lo,hi) in intervals(counts,ps).items():
            valid=np.isfinite(lo)&np.isfinite(hi);cover=valid&(lo<=float(MU))&(hi>=float(MU));nc=int(cover.sum());nv=int(valid.sum());r=nc/len(counts)
            bias=rmse=None
            if point is not None:
                err=point[valid]-float(MU);bias=float(err.mean());rmse=float(np.sqrt((err*err).mean()))
            summary.append(dict(design=design,method=method,reps=len(counts),valid=nv,covered=nc,coverage=r,mcse=math.sqrt(r*(1-r)/len(counts)),mean_width=float((hi[valid]-lo[valid]).mean()),bias=bias,rmse=rmse))
    save('counts.csv',raw);save('summary.csv',summary);save('analytic.csv',theory)
if __name__=='__main__':main()
