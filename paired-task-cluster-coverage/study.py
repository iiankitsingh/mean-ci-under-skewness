from __future__ import annotations
import argparse,csv,json,math,pathlib
from fractions import Fraction as F
from collections import defaultdict
import numpy as np
from scipy.stats import t,norm
SEED=2026122741; REPS=1500; BOOT=399; NS=(20,89);ATTEMPTS=5
P=np.array([[.95,.80,.25,.10],[.65,.40,.60,.43]])
DROPS={'random':[[.03]*4,[.03]*4],'differential_low':[[.07,.05,.01,.01],[.01,.01,.05,.07]],'differential_stress':[[.40,.30,.02,.02],[.02,.02,.30,.40]]}
METHODS=('trial_wald','attempt_welch','cluster_t','paired_bootstrap','equal_task_t')
def exact_targets(drop):
    a,b=[[F(str(x)) for x in row] for row in drop];pa,pb=[[F(str(x)) for x in row] for row in P];zA=[1-x**5 for x in a];zB=[1-x**5 for x in b]
    wa=[(1-a[i])*zB[i] for i in range(4)];wb=[(1-b[i])*zA[i] for i in range(4)];w=[zA[i]*zB[i] for i in range(4)]
    return {'full':sum(x-y for x,y in zip(pa,pb))/4,'ratio':sum(x*y for x,y in zip(wa,pa))/sum(wa)-sum(x*y for x,y in zip(wb,pb))/sum(wb),'equal':sum(w[i]*(pa[i]-pb[i]) for i in range(4))/sum(w),'common_probability':sum(w)/4}
def gen(s,n,r):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,s,n,r,0]));types=rng.integers(0,4,size=n,dtype=np.uint8);drop=np.asarray(list(DROPS.values())[s]);measured=rng.random((2,n,5))>=drop[:,types,None];success=rng.random((2,n,5))<P[:,types,None];return types,measured,success&measured

def analyze(measured,wins,s,n,r):
    counts=measured.sum(2);totalwin=wins.sum(2);common=np.all(counts>0,axis=0);k=counts[:,common];c=totalwin[:,common];m=k.shape[1];errors=(~measured).sum(axis=(1,2));budget=bool(np.all(errors/(n*5)<=.05));base={'matched':m,'measured_a':int(k[0].sum()),'measured_b':int(k[1].sum()),'errors_a':int(errors[0]),'errors_b':int(errors[1]),'budget':int(budget)}
    if m==0:return base,{key:(math.nan,math.nan,math.nan,math.nan) for key in METHODS}
    K=k.sum(1);p=c.sum(1)/K;ratio=float(p[0]-p[1]);equal=float(np.mean(c[0]/k[0]-c[1]/k[1]));out={}
    def add(method,point,se,crit):
        width=se*crit;out[method]=(point,point-width,point+width,se)
    add('trial_wald',ratio,math.sqrt(float(np.sum(p*(1-p)/K))),float(norm.ppf(.975)))
    attempt_k=measured[:,common,:].sum(1);attempt_c=wins[:,common,:].sum(1);attempts=[attempt_c[j][attempt_k[j]>0]/attempt_k[j][attempt_k[j]>0] for j in range(2)]
    if min(map(len,attempts))>=2:
        va,vb=(float(np.var(x,ddof=1)/len(x)) for x in attempts);v=va+vb;df=v*v/(va*va/(len(attempts[0])-1)+vb*vb/(len(attempts[1])-1)) if v>0 else 8.;add('attempt_welch',ratio,math.sqrt(v),float(t.ppf(.975,df)))
    else:out['attempt_welch']=(ratio,math.nan,math.nan,math.nan)
    if m>=2:
        d=(c[0]-p[0]*k[0])/K[0]-(c[1]-p[1]*k[1])/K[1];add('cluster_t',ratio,math.sqrt(m/(m-1)*float(np.sum(d*d))),float(t.ppf(.975,m-1)))
        rng=np.random.default_rng(np.random.SeedSequence([SEED,s,n,r,1]));ix=rng.integers(0,m,size=(BOOT,m));v=c[0][ix].sum(1)/k[0][ix].sum(1)-c[1][ix].sum(1)/k[1][ix].sum(1);lo,hi=np.quantile(v,[.025,.975]);out['paired_bootstrap']=(ratio,float(lo),float(hi),float(np.std(v,ddof=1)))
        dd=c[0]/k[0]-c[1]/k[1];add('equal_task_t',equal,float(np.std(dd,ddof=1)/math.sqrt(m)),float(t.ppf(.975,m-1)))
    else:
        for key in ('cluster_t','paired_bootstrap','equal_task_t'):out[key]=(equal if key=='equal_task_t' else ratio,math.nan,math.nan,math.nan)
    return base,out

def csvout(p,rr):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rr[0]),lineterminator='\n');w.writeheader();w.writerows(rr)
def run(out):
    result=[];targets={};raw={}
    for s,(name,drop) in enumerate(DROPS.items()):
        ts=exact_targets(drop);targets[name]={k:str(v) for k,v in ts.items()}
        for n in NS:
            ty=np.empty((REPS,n),np.uint8);me=np.empty((REPS,2,n,5),bool);wi=np.empty_like(me)
            for r in range(REPS):
                types,measured,wins=gen(s,n,r);ty[r]=types;me[r]=measured;wi[r]=wins;base,methods=analyze(measured,wins,s,n,r)
                for method,(point,lo,hi,se) in methods.items():
                    target=float(ts['equal' if method=='equal_task_t' else 'ratio']);full=float(ts['full']);valid=math.isfinite(lo) and math.isfinite(hi);result.append({'scenario':name,'n':n,'rep':r,'method':method,**base,'point':point,'lo':lo,'hi':hi,'se':se,'valid':int(valid),'target':target,'full_target':full,'cover_target':int(valid and lo<=target<=hi),'cover_full':int(valid and lo<=full<=hi),'sign_flip_full':int(math.isfinite(point) and point*full<0)})
            raw[f'{name}_{n}_types']=ty;raw[f'{name}_{n}_measured']=me;raw[f'{name}_{n}_wins']=wi
            print(name,n,'done',flush=True)
    csvout(out/'intervals.csv',result);np.savez_compressed(out/'raw_trials.npz',**raw);(out/'targets.json').write_text(json.dumps(targets,indent=2,sort_keys=True)+'\n');summarize(out,result)

def summarize(out,rr):
    groups=defaultdict(list);pairs=defaultdict(dict)
    for r in rr:
        key=(r['scenario'],r['n'],r['method']);groups[(*key,'all')].append(r)
        if r['budget']:groups[(*key,'budget_pass')].append(r)
        if r['method'] in ('trial_wald','cluster_t'):pairs[(r['scenario'],r['n'],r['rep'])][r['method']]=r
    summary=[]
    for key,v in sorted(groups.items()):
        s,n,m,subset=key;valid=[r for r in v if r['valid']];points=[r for r in v if math.isfinite(r['point'])];cnt=sum(r['cover_target'] for r in v);N=len(v);cv=cnt/N;summary.append({'scenario':s,'n':n,'method':m,'subset':subset,'attempted':N,'valid':len(valid),'undefined':N-len(valid),'target':v[0]['target'],'full_target':v[0]['full_target'],'coverage_target':cv,'mcse':math.sqrt(cv*(1-cv)/N),'coverage_full':sum(r['cover_full'] for r in v)/N,'mean_width':math.fsum(r['hi']-r['lo'] for r in valid)/len(valid) if valid else math.nan,'bias':math.fsum(r['point']-r['target'] for r in points)/len(points) if points else math.nan,'empirical_sd':float(np.std([r['point'] for r in points],ddof=1)) if len(points)>1 else math.nan,'mean_se':math.fsum(r['se'] for r in valid)/len(valid) if valid else math.nan,'sign_flip_full_rate':sum(r['sign_flip_full'] for r in v)/N,'mean_matched':math.fsum(r['matched'] for r in v)/N,'mean_errors_a':math.fsum(r['errors_a'] for r in v)/N,'mean_errors_b':math.fsum(r['errors_b'] for r in v)/N})
    csvout(out/'summary.csv',summary);contrasts=[]
    for s in DROPS:
        for n in NS:
            d=[v['cluster_t']['cover_target']-v['trial_wald']['cover_target'] for (ss,nn,_),v in pairs.items() if ss==s and nn==n];delta=sum(d)/len(d);mc=float(np.std(d,ddof=1)/math.sqrt(len(d)));contrasts.append({'scenario':s,'n':n,'paired_coverage_difference':delta,'mcse':mc,'low':delta-1.96*mc,'high':delta+1.96*mc,'replicates':len(d),'cluster_only':d.count(1),'wald_only':d.count(-1)})
    csvout(out/'contrasts.csv',contrasts)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=pathlib.Path);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True);run(a.out)
