import argparse
import json
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from learned import (STRIDES, ErrorEstimator, action_features, choose, rollout,
                     collect, windows, train_selector, calibration, test_evaluation)


class Toy(nn.Module):
    def __init__(self,k):
        super().__init__(); self.k=k; self.calls=0
    def forward(self,z,a):
        self.calls+=1
        assert a.shape[1]==self.k
        # State-dependent, stride-dependent systematic errors.
        return z+a.sum(1)+(.01*self.k)*(1+torch.sin(z*self.k))


def models(): return {k:Toy(k) for k in STRIDES}


class AlwaysFour(nn.Module):
    def forward(self,z,a,m): return z.new_tensor([1.,1.,.01,1.])[None].expand(len(z),-1)


def eps(n,seed):
    g=torch.Generator().manual_seed(seed); out=[]
    for i in range(n):
        a=torch.randn(16,3,generator=g)*.1; z=torch.cat([torch.zeros(1,3),a.cumsum(0)])
        out.append(dict(ep=i,z=z,a=a,xy=z[:,:2]))
    return out


class Tests(unittest.TestCase):
    def test_mask_and_ties(self):
        err=torch.tensor([[1.,1.,1.,0.],[1.,1.,1.,1.],[1.,1.,1.,1.]])
        r=torch.tensor([3,8,1])
        self.assertEqual(choose(err,r,'power',0).tolist(),[2,8,1])
        self.assertEqual(choose(err,r,'threshold',0).tolist(),[1,1,1])
        self.assertEqual(choose(err,r,'power',float('inf')).tolist(),[2,8,1])
    def test_action_padding(self):
        a=torch.arange(16).reshape(1,16,1).float()
        x,m=action_features(a,torch.tensor([13]),torch.tensor([3]))
        self.assertEqual(x.flatten().tolist(),[13.,14.,15.,0.,0.,0.,0.,0.])
        self.assertEqual(m.sum().item(),3)
    def test_learned_only_selected_calls(self):
        ms=models(); a=torch.zeros(10,3); z=torch.zeros(3)
        final,seq,calls,sc=rollout(ms,z,a,10,'learned',0.,AlwaysFour())
        self.assertEqual(seq,[4,4,2]); self.assertEqual(calls,3); self.assertEqual(sc,3)
        self.assertEqual([ms[k].calls for k in STRIDES],[0,1,2,0])
        # Changing future targets is impossible on learned path.
        with self.assertRaises(ValueError): rollout(ms,z,a,10,'learned',0.,AlwaysFour(),targets=torch.zeros(11,3))
    def test_no_reinjection(self):
        ms=models(); z=torch.zeros(3); a=torch.zeros(4,3)
        final,seq,calls,_=rollout(ms,z,a,4,'schedule',schedule=[1,1,1,1])
        cur=z.clone()
        for _ in range(4): cur=ms[1](cur[None],a[None,:1])[0]
        torch.testing.assert_close(final,cur)
        self.assertGreater(float(final[0]),.04)
    def test_synthetic_pipeline(self):
        torch.manual_seed(42); device=torch.device('cpu'); ms=models()
        td=collect(ms,windows(eps(14,1),[8,16],1,42),7,42,device)
        vd=collect(ms,windows(eps(7,2),[8,16],1,43),7,43,device)
        self.assertEqual(len(td.tensors),5)
        self.assertTrue((td.tensors[-1].sum(1)>0).all())
        args=argparse.Namespace(hidden=16,lr=.003,batch_size=32,epochs=2,seed=42,horizons=[8,16],budget_divisors=[2,4,8],alphas=[0,.5,float('inf')],random_reps=2)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); selector=train_selector(td,vd,args,device,out)
            cw=windows(eps(3,3),args.horizons,1,44)
            points=calibration(ms,selector,cw,args,device,[0.,.05,float('inf')],out)
            self.assertEqual(len(points),18)
            self.assertTrue(all(p['cal_hops']<=p['budget'] for p in points))
            tw=windows(eps(3,4),args.horizons,1,45)
            test_evaluation(ms,selector,tw,points,args,device,None,out)
            import csv
            with (out/'test_rollouts.csv').open() as f: rows=list(csv.DictReader(f))
            original={(r['episode'],r['start'],r['horizon'],r['method'],r['budget'],r['param']):r for r in rows if not r['method'].startswith('random_')}
            for r in rows:
                seq=list(map(int,r['strides'].split())); self.assertEqual(sum(seq),int(r['horizon']))
                if r['method']=='learned': self.assertEqual(r['hops'],r['predictor_calls']); self.assertEqual(r['hops'],r['selector_calls'])
                if r['method'].startswith('random_'):
                    o=original[(r['episode'],r['start'],r['horizon'],r['method'][7:],r['budget'],r['param'])]
                    self.assertEqual(sorted(seq),sorted(map(int,o['strides'].split())))
            for f in ['selector.pt','operating_points.json','summary.csv','paired_random.csv','report.html','hops.png','mean_rollout_ms.png']: self.assertTrue((out/f).exists())


if __name__=='__main__':
    torch.set_num_threads(1)
    unittest.main()
