import unittest
import math
import numpy as np
from scipy.special import stdtr
import study
import audit

class Controls(unittest.TestCase):
    def test_independent_exact_products(self):
        for m in study.SIZES:
            a,b,c=study.alphas(m)
            self.assertAlmostEqual((1-a)**m,.95**m,places=14)
            self.assertGreaterEqual((1-b)**m,.95)
            self.assertAlmostEqual((1-c)**m,.95,places=14)
            self.assertGreater(study.criticals(m)[1],study.criticals(m)[2])
    def test_independent_t_cdf(self):
        for m in study.SIZES:
            for a,t in zip(study.alphas(m),study.criticals(m)):
                self.assertAlmostEqual(stdtr(29,-t),a/2,places=12)
                self.assertAlmostEqual(audit.cutoff(a),t,places=10)
    def test_sufficient_statistic_matches_direct_centering(self):
        x=np.arange(60,dtype=float).reshape(1,30,2)-7
        for t in study.criticals(2):
            got,w=audit.expected_row(x,t)
            se=x.std(axis=1,ddof=1)/math.sqrt(30)
            np.testing.assert_array_equal(got,np.abs(x.mean(axis=1))<=se*t)
            np.testing.assert_allclose(w,2*se*t,rtol=1e-13)
    def test_fixed_streams_and_batch_scenario(self):
        a=next(study.batches(2,5));b=next(study.batches(2,5));c=next(study.batches(2,9))
        self.assertEqual(a.shape,(500,30,2));np.testing.assert_array_equal(a,b)
        self.assertFalse(np.array_equal(a,c))
    def test_identical_data_nested_intervals(self):
        x=next(study.batches(5,5));se=x.std(axis=1,ddof=1)/math.sqrt(30)
        flags=(np.abs(x.mean(axis=1))[:,:,None]<=se[:,:,None]*study.criticals(5)).all(axis=1)
        self.assertTrue(np.all(~flags[:,0]|flags[:,2]));self.assertTrue(np.all(~flags[:,2]|flags[:,1]))

if __name__=="__main__":unittest.main()
