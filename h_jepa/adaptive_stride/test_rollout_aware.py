import argparse
import csv
import json
import tempfile
import unittest
from pathlib import Path
import torch
from torch import nn
import learned as old
import rollout_aware as ra
from test_learned import models, eps


class Four(nn.Module):
    width=16
    def forward(self,z,a,m,l): return z.new_tensor([1.,1.,0.,1.])[None].expand(len(z),-1)


class Tests(unittest.TestCase):
    def test_tail_mask(self):
        a=torch.arange(16).reshape(1,16,1).float()
        x,m=ra.tail(a,torch.tensor([13]),16,8)
        self.assertEqual(x.flatten().tolist(),[13.,14.,15.,0.,0.,0.,0.,0.]); self.assertEqual(m.sum().item(),3)
        self.assertEqual(ra.pick(torch.tensor([[1.,1.,0.,0.],[0.,0.,0.,0.]]),torch.tensor([3,8])).tolist(),[2,8])
    def test_branch_targets_against_serial(self):
        ms=models(); e=eps(3,22); z=torch.stack([ep['z'] for ep in e]); a=torch.stack([ep['a'] for ep in e]); h=16
        t=torch.tensor([0,5,14]); current=z[torch.arange(3),t]+.13
        err,n,valid=ra.branch_targets(ms,current,a,t,h,z[:,-1],[2,4,8])
        for i in range(3):
            r=h-int(t[i]); aa=a[i,t[i]:]
            for j,k in enumerate(ra.STRIDES):
                self.assertEqual(bool(valid[i,j]),k<=r)
                if k>r: continue
                for c,cap in enumerate([2,4,8]):
                    seq=[k]; rem=r-k
                    while rem:
                        q=max(q for q in ra.STRIDES if q<=rem and q<=cap); seq.append(q); rem-=q
                    final,_,calls,_=old.rollout(ms,current[i],aa,r,'schedule',schedule=seq)
                    torch.testing.assert_close(err[i,j,c],ra.mse(final,z[i,-1])); self.assertEqual(n[i,j,c].item(),calls)
    def test_regrets_and_ranking(self):
        err=torch.tensor([[[.2,.3],[.1,.2],[.05,.1],[.09,.09]]]); n=torch.tensor([[[4.,3.],[3.,2.],[2.,2.],[1.,1.]]]); valid=torch.ones(1,4,dtype=torch.bool)
        target=ra.regrets(err,n,valid,torch.tensor([0.]),torch.tensor(1.))
        self.assertEqual(target.argmin(1).item(),2)
        target2=ra.regrets(err,n,valid,torch.tensor([1.]),torch.tensor(1.))
        self.assertEqual(target2.argmin(1).item(),3)
        self.assertLess(ra.loss_fn(target,target,valid,.5),ra.loss_fn(-target,target,valid,.5))
    def test_inference_only_selected(self):
        ms=models(); a=torch.zeros(10,3); z=torch.zeros(3)
        final,seq,n,sc=ra.rollout(ms,z,a,10,Four(),.1)
        self.assertEqual(seq,[4,4,2]); self.assertEqual(n,3); self.assertEqual(sc,3)
        self.assertEqual([ms[k].calls for k in ra.STRIDES],[0,1,2,0])
        expected,_,_,_=old.rollout(ms,z,a,10,'schedule',schedule=seq); torch.testing.assert_close(final,expected)
        with self.assertRaises(TypeError): ra.rollout(ms,z,a,10,Four(),.1,targets=torch.zeros(11,3))
    def test_batch_matches_serial(self):
        ms=models(); es=eps(3,42); z=torch.stack([e['z'] for e in es]); a=torch.stack([e['a'] for e in es]); selector=Four()
        error,n=ra.batch_rollout(ms,z,a,16,'rollout_aware',.1,selector,None)
        for i in range(len(es)):
            final,seq,calls,_=ra.rollout(ms,z[i,0],a[i],16,selector,.1)
            torch.testing.assert_close(error[i],ra.mse(final,z[i,-1])); self.assertEqual(n[i].item(),calls)
    def test_schedule_library(self):
        s=ra.schedule_library(32,42,2); self.assertEqual(set(map(len,s)),set(range(4,33)))
        self.assertTrue(all(sum(seq)==32 and set(seq)<=set(ra.STRIDES) for seq in s)); self.assertEqual(s,ra.schedule_library(32,42,2))
    def test_main_wiring_and_fresh_exclusion(self):
        import sys
        import types
        from unittest.mock import patch
        try:
            import h5py
            import omegaconf
        except ImportError:
            self.skipTest('optional HDF5/OmegaConf unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); src=root/'original'; prev=root/'local'; out=root/'new'
            (src/'cache').mkdir(parents=True); (src/'checkpoints').mkdir(); (src/'results').mkdir(); prev.mkdir()
            config=root/'config.yaml'; config.write_text('{}'); checkpoint=root/'backbone.ckpt'; checkpoint.write_bytes(b'fake'); norm=root/'normalizer.pt'; norm.write_bytes(b'fake')
            val_file=root/'validation.h5'
            with h5py.File(val_file,'w') as f: f['ep_len']=[100]*14
            train=eps(10,1); cal=eps(2,2); test=eps(2,3)
            for i,e in enumerate(test): e['ep']=i+2
            meta=dict(checkpoint=str(checkpoint),checkpoint_sha256=ra.sha256(checkpoint),normalizer_sha256=ra.sha256(norm),config_sha256=ra.sha256(config),val_file=str(val_file),train_file=str(root/'train.h5'),val_stat=[val_file.stat().st_size,val_file.stat().st_mtime_ns],frameskip=5,train_ids=list(range(10)),cal_ids=[0,1],test_ids=[2,3])
            ra.old.write_json(src/'config.json',dict(args=dict(seed=42,config=str(config)),provenance=meta))
            torch.save(dict(meta=meta,train=train,cal=cal,test=test),src/'cache'/'embeddings.pt')
            hashes={}
            for k,m in models().items():
                f=src/'checkpoints'/f'predictor_k{k}.pt'; torch.save(m.state_dict(),f); hashes[str(k)]=ra.sha256(f)
            (src/'results'/'thresholds.json').write_text('[0,0.05,"inf"]')
            local=old.ErrorEstimator(3,3,16); torch.save(local.state_dict(),prev/'selector.pt')
            ra.old.write_json(prev/'config.json',dict(args=dict(alphas=['0','0.5','inf']),source_provenance=meta,selector_train_ids=list(range(2,10)),selector_validation_ids=[0,1],test_ids=[4,5],cache_sha256=ra.sha256(src/'cache'/'embeddings.pt'),predictor_sha256=hashes,selector_sha256=ra.sha256(prev/'selector.pt'),selector_dimensions=dict(state_dim=3,action_dim=3,hidden=16)))
            argv=['rollout_aware.py','--source',str(src),'--local-source',str(prev),'--out',str(out),'--device','cpu','--horizons','8','--selector-val-episodes','2','--test-episodes','2','--train-episodes','4','--cal-episodes','2','--epochs','1','--collect-batch','4','--batch-size','8','--hidden','8','--action-dim','3','--eval-windows','1','--lambdas','0','1','--random-reps','1','--mix-reps','1']
            def fake_extract(plan,args,meta,checkpoint,device):
                ids=plan[1].tolist(); self.assertTrue(set(ids).isdisjoint(range(6)))
                es=eps(len(ids),5)
                for e,i in zip(es,ids): e['ep']=i
                self.assertTrue((out/'operating_points.json').exists())
                return es
            with patch.dict(sys.modules,{'stable_worldmodel':types.ModuleType('stable_worldmodel'),'hdf5plugin':types.ModuleType('hdf5plugin')}), patch.object(sys,'argv',argv), patch.object(ra,'make_models',side_effect=lambda *a:models()), patch.object(ra.old,'fresh_test',side_effect=fake_extract):
                ra.main()
            record=json.loads((out/'config.json').read_text()); self.assertTrue(set(record['test_ids']).isdisjoint(range(6))); self.assertEqual(record['planned_test_ids'],record['test_ids']); self.assertTrue((out/'report.html').exists())

    def test_synthetic_pipeline(self):
        torch.manual_seed(42); device=torch.device('cpu'); ms=models(); local=old.ErrorEstimator(3,3,16).eval()
        args=argparse.Namespace(hidden=16,action_dim=4,dropout=.1,lr=.003,weight_decay=.01,rank_weight=.5,batch_size=32,epochs=2,seed=42,split_seed=2026,horizons=[8,16],budget_divisors=[2,4,8],alphas=[0,.5,float('inf')],lambdas=[0,.1,1],random_reps=2,mix_reps=1,continuation_caps=[2,4,8],label_every=2,collect_batch=7)
        tw=old.windows(eps(14,1),args.horizons,1,42); vw=old.windows(eps(7,2),args.horizons,1,43)
        td=ra.collect(ms,local,tw,args,device,42); vd=ra.collect(ms,local,vw,args,device,43)
        self.assertEqual(len(td.tensors),6)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp); selector=ra.train_selector(ms,local,td,vd,vw,args,device,out)
            cw=old.windows(eps(3,3),args.horizons,1,44)
            points=ra.calibrate(ms,selector,local,cw,args,device,[0.,.05,float('inf')],out)
            self.assertEqual(len(points),30); self.assertTrue(all(p['cal_hops']<=p['budget'] for p in points))
            ra.evaluate(ms,selector,local,old.windows(eps(3,4),args.horizons,1,45),points,args,device,None,out)
            with (out/'test_rollouts.csv').open() as f: rows=list(csv.DictReader(f))
            originals={(r['episode'],r['start'],r['horizon'],r['method'],r['budget'],r['param']):r for r in rows if not r['method'].startswith('random_')}
            for r in rows:
                seq=list(map(int,r['strides'].split())); self.assertEqual(sum(seq),int(r['horizon']))
                if r['method']=='rollout_aware':
                    self.assertEqual(r['hops'],r['predictor_calls']); self.assertEqual(int(r['selector_calls']),0 if r['param']=='inf' else len(seq))
                if r['method'].startswith('random_'):
                    o=originals[(r['episode'],r['start'],r['horizon'],r['method'][7:],r['budget'],r['param'])]; self.assertEqual(sorted(seq),sorted(map(int,o['strides'].split())))
            for f in ['selector.pt','calibration.csv','operating_points.json','summary.csv','paired_random.csv','paired_baselines.csv','report.html','hops.png','mean_rollout_ms.png','selector_loss.png','paired_random.png']: self.assertTrue((out/f).exists())


if __name__=='__main__':
    torch.set_num_threads(1); unittest.main()
