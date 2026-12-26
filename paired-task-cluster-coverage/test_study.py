import unittest
from fractions import Fraction as F
import numpy as np
import study as m
class Test(unittest.TestCase):
 def test_random_target(self):
  t=m.exact_targets(m.DROPS['random']);self.assertEqual(t['full'],F(1,200));self.assertEqual(t['ratio'],t['full']);self.assertEqual(t['equal'],t['full'])
 def test_differential_target(self):
  t=m.exact_targets(m.DROPS['differential_low']);self.assertNotEqual(t['ratio'],t['full'])
 def test_repeatability(self):
  a=m.gen(1,20,0);b=m.gen(1,20,0);self.assertTrue(all(np.array_equal(x,y) for x,y in zip(a,b)));self.assertTrue(np.all(~a[2]|a[1]))
 def test_identical(self):
  v=np.ones((2,20,5),dtype=bool);w=np.zeros_like(v);base,stats=m.analyze(v,w,0,20,0);self.assertEqual(base['matched'],20);self.assertTrue(all(x[:3]==(0.,0.,0.) for x in stats.values()))
 def test_no_common(self):
  v=np.zeros((2,20,5),dtype=bool);base,stats=m.analyze(v,v,0,20,0);self.assertEqual(base['matched'],0);self.assertTrue(all(np.isnan(x[0]) for x in stats.values()))
if __name__=='__main__':unittest.main()
