import math,unittest
import numpy as np
from study import D,integer_masses,intervals,row_results,GRID,METHODS
class Test(unittest.TestCase):
    def test_extreme_masses(self):
        self.assertEqual(integer_masses(4,0),[D**4,0,0,0,0])
        self.assertEqual(integer_masses(4,D),[0,0,0,0,D**4])
    def test_fair_coin(self):
        self.assertEqual(integer_masses(4,D//2),[x*(D//2)**4 for x in [1,4,6,4,1]])
    def test_direct_integer_oracle(self):
        for n in range(1,19):
            for a in [1,1000,17777,50000,99800,99999]:
                self.assertEqual(integer_masses(n,a),[math.comb(n,k)*a**k*(D-a)**(n-k) for k in range(n+1)])
    def test_intervals(self):
        for n in [1,10,30,100,300]:
            for m,(l,h) in intervals(n).items():
                self.assertTrue(np.all((l>=0)&(l<=h)&(h<=1)))
                np.testing.assert_allclose(l,1-h[::-1],atol=1e-12)
            self.assertEqual(intervals(n)["wald"][1][0],0)
            self.assertEqual(intervals(n)["jeffreys_endpoints"][0][0],0)
            self.assertGreater(intervals(n)["jeffreys"][0][0],0)
    def test_selected_points(self):
        for n in [1,2,10,30,100]:
            for a in [0,1,100,1000,30000,50000,99000,99999,D]:
                r,deg,d=row_results(n,a,intervals(n))
                self.assertLess(d,1e-10)
                self.assertGreaterEqual(r["clopper_pearson"][0],.95)
                self.assertTrue(0<=deg<=1)
    def test_rare_degenerate(self):
        r,deg,_=row_results(100,1,intervals(100))
        self.assertLess(r["wald"][0],1-deg+1e-12)
        self.assertGreater(r["clopper_pearson"][0],.99)
        self.assertEqual(row_results(100,0,intervals(100))[0]["jeffreys"][0],0)
        self.assertGreater(r["jeffreys_endpoints"][0],.99)
