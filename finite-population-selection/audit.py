"""Independent rational interval/metric audit and binomial polynomial convolution."""
from fractions import Fraction as F
from collections import defaultdict
from statistics import NormalDist
import csv,math
import numpy as np
from scipy.signal import fftconvolve
P=[(0,0,120),(0,1,60),(0,3,45),(0,10,15),(1,1,30),(1,4,90),(1,7,90),(1,10,30)]
N=sum(c for s,y,c in P);MU=F(sum(c*y for s,y,c in P),N)
Z=NormalDist().inv_cdf(.975)
def probs(design):
    if design=='equal':return [F(1,2)]*8
    if design=='stratum':return [F(3,4)]*4+[F(1,4)]*4
    if design=='outcome':return [F(3,4),F(3,4),F(1,2),F(1,4),F(3,4),F(1,2),F(1,4),F(1,4)]
    if design=='rare_high':return [F(1,20) if y==10 else F(1,2) for s,y,n in P]
    raise KeyError(design)
def mom(cc,yy,size):
    n=sum(cc)
    if n<2:return None,None
    m=F(sum(y*k for y,k in zip(yy,cc)),n)
    s=sum(k*(F(y)-m)**2 for y,k in zip(yy,cc))/(n-1)
    return m,s*(1-F(n,size))/n
def triple(m,var,mult=Z):
    if m is None or var is None:return None
    m=float(m);h=mult*math.sqrt(float(var));return m,m-h,m+h
def oracle(count,ps):
    y=[row[1] for row in P];n=sum(count);total=sum(c*v for c,v in zip(count,y))
    complete,v=mom(count,y,N);a,va=mom(count[:4],y[:4],240);b,vb=mom(count[4:],y[4:],240)
    ht=sum(F(c*v)/p for c,v,p in zip(count,y,ps))/N
    vh=sum(c*(1-p)*F(v*v)/(p*p) for c,v,p in zip(count,y,ps))/(N*N)
    var=sum(size*(1-p)*F(v*v)/(p*N*N) for (_,v,size),p in zip(P,ps))
    w=sum(F(c)/p for c,p in zip(count,ps))
    hajek=None if not w else ht*N/w
    hv=None if hajek is None else sum(c*(1-p)*(F(v)-hajek)**2/(p*p) for c,v,p in zip(count,y,ps))/(w*w)
    return {'complete':triple(complete,v),'stratified':None if a is None or b is None else triple((a+b)/2,(va+vb)/4),
            'ht_est':triple(ht,vh),'ht_known':triple(ht,var),'ht_cheb':triple(ht,var,math.sqrt(20)),
            'hajek':triple(hajek,hv),'bounds':(None,total/N,(total+10*(N-n))/N)}
def close(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-12,rel_tol=1e-10),(a,b)
def check_distribution(row,ps):
    den=math.lcm(*[(F(y)/p).denominator for (_,y,_),p in zip(P,ps)])
    dist=np.array([1.])
    for (_,y,n),p in zip(P,ps):
        w=int(den*F(y)/p)
        if w==0:continue
        arr=np.zeros(w*n+1)
        for k in range(n+1):
            arr[k*w]=float(math.comb(n,k)*p**k*(1-p)**(n-k))
        dist=fftconvolve(dist,arr)
    assert dist.min()>-1e-12
    grid=np.arange(len(dist))/(den*N)
    var=sum(size*(1-p)*F(y*y)/(p*N*N) for (_,y,size),p in zip(P,ps))
    assert F(row['exact_mean'])==MU and F(row['exact_variance'])==var
    close(math.fsum(dist),row['pmf_mass']);close(math.fsum(dist*grid),row['pmf_mean'])
    close(math.fsum(dist*(grid-float(MU))**2),row['pmf_variance'])
    norm=math.fsum(dist[np.abs(grid-float(MU))<=Z*math.sqrt(float(var))])
    # Compare on exact integer lattice for Chebyshev endpoints.
    cheb=math.fsum(float(v) for i,v in enumerate(dist) if (F(i,den*N)-MU)**2<=20*var)
    close(norm,row['known_normal_coverage']);close(cheb,row['known_chebyshev_coverage'])
def main():
    groups=defaultdict(list);seen=set()
    for r in csv.DictReader(open('counts.csv')):
        d=r['design'];i=int(r['replicate']);assert (d,i) not in seen;seen.add((d,i));c=[int(r[f'c{j}']) for j in range(8)]
        assert all(0<=v<=P[j][2] for j,v in enumerate(c))
        for method,t in oracle(c,probs(d)).items():groups[d,method].append(t)
    assert len(seen)==40000
    for r in csv.DictReader(open('summary.csv')):
        rows=groups[r['design'],r['method']];valid=[v for v in rows if v is not None];n=len(rows);nv=len(valid)
        covered=sum(lo<=float(MU)<=hi for point,lo,hi in valid)
        assert (n,nv,covered)==tuple(int(r[k]) for k in ('reps','valid','covered'))
        rate=covered/n;close(rate,r['coverage']);close(math.sqrt(rate*(1-rate)/n),r['mcse'])
        close(math.fsum(hi-lo for _,lo,hi in valid)/nv,r['mean_width'])
        if r['method']!='bounds':
            err=[v[0]-float(MU) for v in valid]
            close(math.fsum(err)/nv,r['bias']);close(math.sqrt(math.fsum(x*x for x in err)/nv),r['rmse'])
        else:assert r['bias']==r['rmse']==''
    for r in csv.DictReader(open('analytic.csv')):check_distribution(r,probs(r['design']))
    print('Independent audit PASS: 40,000 grouped-count samples, 280,000 interval reconstructions, 28 summary rows, four exact rational design moments and independent FFT-convolved binomial lattice coverage checks.')
if __name__=='__main__':main()
