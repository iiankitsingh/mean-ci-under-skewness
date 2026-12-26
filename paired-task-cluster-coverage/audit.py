"""Independent audit of retained Monte Carlo trial bits, ratios, CIs and aggregates."""
import argparse,csv,json,math,pathlib
from collections import defaultdict
from fractions import Fraction as F
import numpy as np
from scipy.stats import t
SEED=2026122741;P=[[95,80,25,10],[65,40,60,43]];D={'random':[[3]*4,[3]*4],'differential_low':[[7,5,1,1],[1,1,5,7]],'differential_stress':[[40,30,2,2],[2,2,30,40]]}
def rr(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def eq(a,b,tol=1e-12):
    a,b=float(a),float(b);assert (math.isnan(a) and math.isnan(b)) or math.isclose(a,b,abs_tol=tol,rel_tol=1e-11),(a,b)
def target(d):
    # Independent sum over the exact binomial distribution of trial-count pairs.
    denom=[F(0),F(0)];numer=[F(0),F(0)];equal_num=F(0);prob=F(0)
    for typ in range(4):
        probs=[F(P[j][typ],100) for j in range(2)];q=[F(d[j][typ],100) for j in range(2)]
        for a in range(1,6):
            for b in range(1,6):
                w=F(1,4)*math.comb(5,a)*(1-q[0])**a*q[0]**(5-a)*math.comb(5,b)*(1-q[1])**b*q[1]**(5-b);prob+=w;equal_num+=w*(probs[0]-probs[1]);
                for j,k in enumerate((a,b)):denom[j]+=w*k;numer[j]+=w*k*probs[j]
    return {'full':F(sum(P[0])-sum(P[1]),400),'ratio':numer[0]/denom[0]-numer[1]/denom[1],'equal':equal_num/prob,'common_probability':prob}
def main(out):
    targets=json.loads((out/'targets.json').read_text());rows=rr(out/'intervals.csv');assert len(rows)==45000;index={(r['scenario'],int(r['n']),int(r['rep']),r['method']):r for r in rows};assert len(index)==45000;raw=np.load(out/'raw_trials.npz',allow_pickle=False);assert len(raw.files)==18
    for si,(scenario,drop) in enumerate(D.items()):
        true=target(drop);assert targets[scenario]=={k:str(v) for k,v in true.items()}
        for n in (20,89):
            prefix=f'{scenario}_{n}_';types=raw[prefix+'types'];mm=raw[prefix+'measured'];ww=raw[prefix+'wins'];assert types.shape==(1500,n) and mm.shape==ww.shape==(1500,2,n,5);assert np.all(~ww|mm)
            for rep in range(1500):
                gen=np.random.default_rng([SEED,si,n,rep,0]);ty=gen.integers(0,4,n,dtype=np.uint8);assert np.array_equal(ty,types[rep]);m=gen.random((2,n,5))>=np.array(drop)[:,ty,None]/100.;w=(gen.random((2,n,5))<np.array(P)[:,ty,None]/100.)&m;assert np.array_equal(m,mm[rep]) and np.array_equal(w,ww[rep]);counts=np.count_nonzero(m,axis=-1);win=np.count_nonzero(w,axis=-1);ci=np.flatnonzero((counts[0]>0)&(counts[1]>0));M=len(ci);err=[n*5-int(m[j].sum()) for j in (0,1)];budget=int(max(err)/(n*5)<=.05);k=counts[:,ci];c=win[:,ci]
                # Reference functions use covariance decomposition and Python arithmetic.
                result={};KA,KB=(int(k[j].sum()) for j in range(2));assert M>=2 # no undefined draw occurred in the fixed study
                pa,pb=F(int(c[0].sum()),KA),F(int(c[1].sum()),KB);delta=float(pa-pb);ed=[F(int(c[0,i]),int(k[0,i]))-F(int(c[1,i]),int(k[1,i])) for i in range(M)];equal=float(sum(ed,F(0))/M)
                se=math.sqrt(float(pa*(1-pa)/KA+pb*(1-pb)/KB));result['trial_wald']=(delta,delta-1.959963984540054*se,delta+1.959963984540054*se,se)
                attempt=[]
                for j in (0,1):
                    yy=[]
                    for attempt_id in range(5):
                        count=int(m[j,ci,attempt_id].sum());
                        if count:yy.append(int(w[j,ci,attempt_id].sum())/count)
                    attempt.append(yy)
                assert min(map(len,attempt))>=2;v=[float(np.std(aa,ddof=1)**2/len(aa)) for aa in attempt];vs=sum(v);df=vs**2/sum(vi**2/(len(aa)-1) for vi,aa in zip(v,attempt)) if vs else 8.;se=math.sqrt(vs);crit=float(t.ppf(.975,df));result['attempt_welch']=(delta,delta-crit*se,delta+crit*se,se)
                da=[float(F(int(c[0,i]),KA)-pa*F(int(k[0,i]),KA)) for i in range(M)];db=[float(F(int(c[1,i]),KB)-pb*F(int(k[1,i]),KB)) for i in range(M)];var=M/(M-1)*(math.fsum(x*x for x in da)+math.fsum(x*x for x in db)-2*math.fsum(a*b for a,b in zip(da,db)));se=math.sqrt(max(0,var));crit=float(t.ppf(.975,M-1));result['cluster_t']=(delta,delta-crit*se,delta+crit*se,se)
                se=math.sqrt(math.fsum((float(z)-equal)**2 for z in ed)/(M*(M-1)));result['equal_task_t']=(equal,equal-crit*se,equal+crit*se,se)
                # Same fixed RNG draws, independently obtain each draw's task multiplicities.
                sample=np.random.default_rng([SEED,si,n,rep,1]).integers(0,M,size=(399,M));multiplicity=np.zeros((399,M),dtype=np.int16);np.add.at(multiplicity,(np.arange(399)[:,None],sample),1);bv=(multiplicity@c[0])/(multiplicity@k[0])-(multiplicity@c[1])/(multiplicity@k[1]);ordered=sorted(map(float,bv));defq=lambda p:ordered[int(np.floor(p*398))]+(ordered[int(np.ceil(p*398))]-ordered[int(np.floor(p*398))])*(p*398-int(np.floor(p*398)));result['paired_bootstrap']=(delta,defq(.025),defq(.975),float(np.std(bv,ddof=1)))
                for method,(point,lo,hi,se) in result.items():
                    r=index[scenario,n,rep,method];tt=float(true['equal' if method=='equal_task_t' else 'ratio']);f=float(true['full']);assert int(r['valid'])==1;assert int(r['matched'])==M and int(r['measured_a'])==KA and int(r['measured_b'])==KB and int(r['errors_a'])==err[0] and int(r['errors_b'])==err[1] and int(r['budget'])==budget
                    for key,val in [('point',point),('lo',lo),('hi',hi),('se',se),('target',tt),('full_target',f)]:eq(r[key],val)
                    # Tiny roundoff at an exactly equal mathematical endpoint is checked using persisted interval endpoints, whose values match above.
                    assert int(r['cover_target'])==int(float(r['lo'])<=tt<=float(r['hi'])) and int(r['cover_full'])==int(float(r['lo'])<=f<=float(r['hi'])) and int(r['sign_flip_full'])==int(float(r['point'])*f<0)
            print('audited',scenario,n,flush=True)
    sm=rr(out/'summary.csv');group=defaultdict(list)
    for r in rows:
        k=(r['scenario'],r['n'],r['method']);group[(*k,'all')].append(r)
        if int(r['budget']):group[(*k,'budget_pass')].append(r)
    assert len(sm)==len(group)
    for r in sm:
        v=group[r['scenario'],r['n'],r['method'],r['subset']];N=len(v);assert int(r['attempted'])==int(r['valid'])==N and int(r['undefined'])==0;cov=sum(int(x['cover_target']) for x in v)/N;eq(r['coverage_target'],cov);eq(r['mcse'],math.sqrt(cov*(1-cov)/N));eq(r['coverage_full'],sum(int(x['cover_full']) for x in v)/N);eq(r['mean_width'],math.fsum(float(x['hi'])-float(x['lo']) for x in v)/N);eq(r['bias'],math.fsum(float(x['point'])-float(x['target']) for x in v)/N);eq(r['empirical_sd'],np.std([float(x['point']) for x in v],ddof=1));eq(r['mean_se'],math.fsum(float(x['se']) for x in v)/N);eq(r['sign_flip_full_rate'],sum(int(x['sign_flip_full']) for x in v)/N)
        for key in ['matched','errors_a','errors_b']:eq(r['mean_'+key],math.fsum(int(x[key]) for x in v)/N)
    for r in rr(out/'contrasts.csv'):
        s,n=r['scenario'],int(r['n']);d=[int(index[s,n,i,'cluster_t']['cover_target'])-int(index[s,n,i,'trial_wald']['cover_target']) for i in range(1500)];diff=sum(d)/1500;mc=np.std(d,ddof=1)/math.sqrt(1500);eq(r['paired_coverage_difference'],diff);eq(r['mcse'],mc);eq(r['low'],diff-1.96*mc);eq(r['high'],diff+1.96*mc);assert d.count(1)==int(r['cluster_only']) and d.count(-1)==int(r['wald_only'])
    print('PASS: exact finite-binomial population targets; 9000 independent sample seeds and all retained trial bits; 45000 CIs; all summaries and contrasts.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();main(a.out)
