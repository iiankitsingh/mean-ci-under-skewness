import unittest,math,statistics as st,itertools
import numpy as np
from compare import compute,scenario
from scipy.stats import t
from statistics import NormalDist
def quantile(a,p):
    a=sorted(a);q=p*(len(a)-1);i=int(q);return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(q-i)
def reference(data,draws):
    n=len(data);m=st.mean(data);se=st.stdev(data)/math.sqrt(n)
    res=[[data[j] for j in row] for row in draws]
    means=[st.mean(r) for r in res];sds=[st.stdev(r)/math.sqrt(n) for r in res]
    lo,hi=[quantile(means,p) for p in [.025,.975]];h=t.ppf(.975,n-1)*se
    out=dict(student_t=(m-h,m+h),percentile=(lo,hi),basic=(2*m-hi,2*m-lo))
    ts=[(a-m)/b for a,b in zip(means,sds) if b>0]
    out["bootstrap_t"]=(m-quantile(ts,.975)*se,m-quantile(ts,.025)*se)
    jack=[st.mean(data[:j]+data[j+1:]) for j in range(n)];jbar=st.mean(jack);d=[jbar-j for j in jack]
    acc=sum(v**3 for v in d)/(6*sum(v*v for v in d)**1.5)
    B=len(means);rank=(sum(v<m for v in means)+.5*sum(v==m for v in means))/B;rank=max(.5/B,min(1-.5/B,rank))
    norm=NormalDist();z0=norm.inv_cdf(rank)
    probs=[]
    for p in (.025,.975):
        z=z0+norm.inv_cdf(p);probs.append(norm.cdf(z0+z/(1-acc*z)))
    out["bca"]=tuple(quantile(means,p) for p in probs)
    return out,B-len(ts)
class TestMethods(unittest.TestCase):
    def setUp(self):
        self.x=np.array([1.,2.,4.,8.]);self.draws=np.array(list(itertools.product(range(4),repeat=4)))
    def test_exact_exhaustive_fixture(self):
        actual,drop,_=compute(self.x,self.draws)
        expected,d=reference(self.x.tolist(),self.draws.tolist())
        self.assertEqual(d,drop)
        for method in expected:np.testing.assert_allclose(expected[method],actual[method],rtol=1e-12,atol=1e-12)
    def test_translation(self):
        a,_,_=compute(self.x,self.draws);b,_,_=compute(self.x+16,self.draws)
        for m in a:np.testing.assert_allclose(np.array(a[m])+16,b[m],rtol=1e-12,atol=1e-12)
    def test_positive_scale(self):
        a,_,_=compute(self.x,self.draws);b,_,_=compute(2*self.x,self.draws)
        for m in a:np.testing.assert_allclose(np.array(a[m])*2,b[m],rtol=1e-12,atol=1e-12)
    def test_degenerate_draws(self):
        a,d,c=compute(self.x,np.zeros((20,4),dtype=int))
        self.assertEqual(d,20);self.assertTrue(math.isnan(a["bootstrap_t"][0]));self.assertEqual(c,1)
    def test_constant_observed_sample(self):
        a,d,c=compute(np.ones(4),self.draws)
        self.assertEqual(d,len(self.draws));self.assertTrue(math.isnan(a["bootstrap_t"][0]));self.assertTrue(math.isnan(a["bca"][0]))
    def test_replay(self):
        self.assertEqual(scenario("normal",10,8,99,123),scenario("normal",10,8,99,123))
if __name__=="__main__":unittest.main()
