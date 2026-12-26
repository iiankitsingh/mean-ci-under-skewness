import math, unittest
import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import norm
from study import block_len,truth,stationary,hac_se,block_means,intervals

class Tests(unittest.TestCase):
    def test_block_lengths(self):
        self.assertEqual((block_len(60),block_len(240)),(4,7))
    def test_known_covariance_direct_matrix(self):
        for kind in ("gaussian","lognormal"):
            for n in (60,240):
                for phi in (0.,.5,.9):
                    cov=np.array([[phi**abs(i-j) for j in range(n)] for i in range(n)])
                    if kind=="lognormal": cov=math.e*(np.exp(cov)-1)
                    self.assertAlmostEqual(truth(kind,phi,n)[1],math.sqrt(cov.sum())/n,places=13)
    def test_stationary_init_and_recurrence(self):
        rng=np.random.default_rng(707)
        phi=.9
        got=stationary(rng,3,5,phi)
        z=np.random.default_rng(707).normal(size=(3,5))
        expected=z.copy()
        for j in range(3):
            for k in range(1,5):
                expected[j,k]=phi*expected[j,k-1]+math.sqrt(1-phi**2)*z[j,k]
        assert_allclose(got,expected,rtol=0,atol=1e-15)
    def test_hac_against_explicit_quadratic_form(self):
        x=np.array([[3.,-2.,5.,1.,4.],[2.,2.,2.,2.,2.]])
        for L in (1,2,3,5):
            for i,row in enumerate(x):
                n=len(row); centered=row-row.mean()
                weights=np.array([[max(0.,1-abs(j-k)/L) for j in range(n)] for k in range(n)])
                want=math.sqrt(max(float(centered@weights@centered)/(n*(n-1)),0))
                self.assertAlmostEqual(hac_se(x,L)[i],want,places=14)
    def test_block_means_against_explicit_wrapped_truncated_lists(self):
        x=np.array([[1.,2.,7.,11.,20.],[5.,8.,10.,1.,-2.]])
        starts=np.array([[[4,3],[0,4],[2,1]],[[4,1],[3,0],[2,2]]])
        got=block_means(x,starts,3)
        for i in range(2):
            for j,si in enumerate(starts[i]):
                values=[x[i,(s+k)%5] for s in si for k in range(3)][:5]
                self.assertAlmostEqual(got[i,j],sum(values)/5,places=14)
    def test_iid_hac_l1_agreement(self):
        x=np.array([[1.,2.,4.,8.]])
        assert_allclose(hac_se(x,1),x.std(axis=1,ddof=1)/2)
    def test_exact_gaussian_oracle_only(self):
        x=np.array([[1.,3.,-2.,-4.]])
        starts={2:np.array([[[1,1],[0,1],[3,0]]])}
        mu,ints=intervals(x,starts,"gaussian",.5)
        lo,hi,se=ints["known_cov_gaussian"]
        assert_allclose(hi-mu,norm.ppf(.975)*se)
        self.assertNotIn("known_cov_gaussian",intervals(np.exp(x),starts,"lognormal",.5)[1])

if __name__=="__main__":unittest.main()
