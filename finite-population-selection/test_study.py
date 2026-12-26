import unittest
from fractions import Fraction as F
import numpy as np
from study import POP,N,MU,analytic,lattice,prob,intervals,distribution
class Tests(unittest.TestCase):
    def test_population(self):self.assertEqual(N,480);self.assertEqual(MU,F(111,32))
    def test_toy_moments(self):
        self.assertEqual(analytic([(0,0,1),(0,1,1)],[F(1,2)]*2),(F(1,2),F(1,4)))
    def test_toy_lattice(self):
        pmf,den=lattice([(0,0,1),(0,1,1)],[F(1,2)]*2)
        self.assertEqual(den,2);np.testing.assert_allclose(pmf,[.5,0,.5],atol=1e-15)
    def test_all_observed_bounds(self):
        c=np.array([[n for s,y,n in POP]])
        for m in ('complete','stratified','bounds'):
            _,lo,hi=intervals(c,[F(1,2)]*8)[m]
            np.testing.assert_allclose(lo,float(MU));np.testing.assert_allclose(hi,float(MU))
    def test_no_observation(self):
        c=np.zeros((1,8),dtype=int)
        _,lo,hi=intervals(c,[F(1,2)]*8)['bounds']
        self.assertEqual((float(lo[0]),float(hi[0])),(0,10))
        _,lo,_=intervals(c,[F(1,2)]*8)['complete'];self.assertTrue(np.isnan(lo[0]))
    def test_rare_high_design(self):
        self.assertEqual(prob('rare_high',0,10),F(1,20));self.assertEqual(prob('rare_high',1,7),F(1,2))
    def test_toy_convolution(self):
        a=distribution([(0,1,1),(0,2,1)],[F(1,2),F(1,2)])
        self.assertEqual(a['exact_mean'],'3/2');self.assertAlmostEqual(a['pmf_mass'],1)
if __name__=='__main__':unittest.main()
