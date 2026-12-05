import unittest
import torch
from core import rollout, STRIDES

class Toy:
    def __init__(self,k,bias=0): self.k=k; self.bias=bias
    def __call__(self,z,a): return z+a.sum(1)+self.bias

class Tests(unittest.TestCase):
    def setUp(self):
        self.z=torch.arange(17.).reshape(-1,1); self.a=torch.ones(16,1)
    def test_longest(self):
        m={k:Toy(k) for k in STRIDES}; final,r=rollout(self.z,self.a,m,16,epsilon=0)
        self.assertEqual([v['k'] for v in r],[8,8]); self.assertEqual(float(final),16); self.assertEqual(sum(v['oracle_calls'] for v in r),8)
    def test_fallback_and_no_reinjection(self):
        m={k:Toy(k,1) for k in STRIDES}; final,r=rollout(self.z,self.a,m,8,epsilon=0)
        self.assertEqual([v['k'] for v in r],[1]*8); self.assertEqual(float(final),16); self.assertTrue(all(v['violation'] for v in r))
        final,_=rollout(self.z,self.a,m,8,epsilon=0,teacher=True); self.assertEqual(float(final),9)
    def test_common_endpoint(self):
        m={k:Toy(k) for k in STRIDES}; final,r=rollout(self.z,self.a,m,16,schedule=[8,4,2,1,1]); self.assertEqual(float(final),16); self.assertEqual(len(r),5)
    def test_threshold(self):
        m={k:Toy(k,0 if k<=4 else 1) for k in STRIDES}; _,r=rollout(self.z,self.a,m,16,epsilon=.01); self.assertEqual([v['k'] for v in r],[4]*4)
if __name__=='__main__': unittest.main()
