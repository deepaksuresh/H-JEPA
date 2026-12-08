"""Experiment 2: error-estimating selector, independent frozen predictors.
Run from h_jepa/. Reuses Experiment 1's run.py and core.py. Trusted local assets only.
"""
import argparse
import base64
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from core import STRIDES, mse
from run import make_models, extract, seed_all, sha256, atomic_save

K = max(STRIDES)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f'No rows for {path}')
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def windows(episodes, horizons, per_ep, seed):
    rng = np.random.default_rng(seed)
    result = []
    for h in horizons:
        count = 0
        for ep in episodes:
            n = len(ep['z']) - h
            if n <= 0:
                continue
            for st in sorted(rng.choice(n, min(n, per_ep), replace=False)):
                result.append((ep, int(st), h)); count += 1
        if count == 0:
            raise ValueError(f'No eligible windows for horizon {h}')
    return result


def action_features(a, t, remaining):
    """a [B,H,A], t/remaining [B]; only known candidate action prefix, padded + mask."""
    offsets = torch.arange(K, device=a.device)[None, :]
    valid = offsets < remaining[:, None]
    idx = (t[:, None] + offsets).clamp(max=a.shape[1]-1)
    chunk = a[torch.arange(len(a), device=a.device)[:, None], idx]
    return chunk.masked_fill(~valid[..., None], 0), valid


class ErrorEstimator(nn.Module):
    """One cheap MLP, four positive error estimates; no stride head is called here."""
    def __init__(self, d, ad, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + K*ad + K, hidden), nn.LayerNorm(hidden),
                                 nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, len(STRIDES)))
        self.register_buffer('scale', torch.ones(len(STRIDES)))

    def normalized(self, z, actions, mask):
        return F.softplus(self.net(torch.cat([z, actions.flatten(1), mask.float()], dim=1)))

    def forward(self, z, actions, mask):
        return self.normalized(z, actions, mask) * self.scale


def choose(errors, remaining, kind, param):
    """Vectorized rule; ties favor longer strides. Infeasible candidates excluded."""
    ks = torch.tensor(STRIDES, device=errors.device)
    feasible = ks[None] <= remaining[:, None]
    if kind == 'threshold':
        ok = feasible & (errors <= param)
        return torch.where(ok, ks, 0).max(dim=1).values.clamp_min(1)
    if kind != 'power':
        raise ValueError(kind)
    if param == float('inf'):
        return torch.where(feasible, ks, 0).max(dim=1).values
    scores = (errors / ks.float().pow(param)).masked_fill(~feasible, float('inf'))
    return ks[len(STRIDES)-1-scores.flip(1).argmin(1)]


@torch.no_grad()
def candidates(models, z, a, current, t, h):
    """All feasible candidate errors on same current state, training/oracle only."""
    B = len(current); device = current.device
    errors = torch.zeros(B, len(STRIDES), device=device)
    preds = torch.zeros(B, len(STRIDES), current.shape[-1], device=device)
    valid = torch.zeros(B, len(STRIDES), dtype=torch.bool, device=device)
    for j,k in enumerate(STRIDES):
        ix = torch.where(t+k <= h)[0]
        if not len(ix): continue
        ai = t[ix,None] + torch.arange(k,device=device)[None]
        pred = models[k](current[ix], a[ix[:,None],ai])
        err = mse(pred, z[ix,t[ix]+k])
        if not torch.isfinite(err).all(): raise FloatingPointError('Nonfinite candidate error')
        preds[ix,j] = pred; errors[ix,j] = err; valid[ix,j] = True
    return errors, preds, valid


@torch.no_grad()
def collect(models, episode_windows, batch, seed, device):
    """Collect labels from a mix of teacher, fixed, random and power-oracle states.
    All target data stays in the training episodes. No inference-time labels.
    """
    rng = torch.Generator(device=device).manual_seed(seed)
    buffers = [[] for _ in range(5)]
    for h in sorted(set(w[2] for w in episode_windows)):
        group = [w for w in episode_windows if w[2] == h]
        for start in range(0,len(group),batch):
            g = group[start:start+batch]; b=len(g)
            z = torch.stack([ep['z'][st:st+h+1] for ep,st,_ in g]).to(device)
            a = torch.stack([ep['a'][st:st+h] for ep,st,_ in g]).to(device)
            # 0..3 fixed; 4 random; 5 oracle power; 6 teacher-reset random.
            mode = (torch.arange(start,start+b,device=device) + seed) % 7
            t=torch.zeros(b,dtype=torch.long,device=device); cur=z[:,0]
            while len(t):
                teacher = mode == 6
                cur = torch.where(teacher[:,None], z[torch.arange(len(t),device=device),t], cur)
                errs,preds,valid = candidates(models,z,a,cur,t,h)
                acts,mask = action_features(a,t,h-t)
                for buf,v in zip(buffers,(cur,acts,mask,errs,valid)): buf.append(v.cpu())
                ks = torch.tensor(STRIDES,device=device)
                fixed = ks[mode.clamp(max=3)]
                feasible = ks[None] <= (h-t)[:,None]
                fixed = torch.where(feasible & (ks[None]<=fixed[:,None]),ks,0).max(1).values
                random_k = ks[torch.rand(valid.shape,device=device,generator=rng).masked_fill(~valid,-1).argmax(1)]
                oracle = choose(errs,h-t,'power',0.5)
                selected = torch.where(mode<4,fixed,torch.where(mode==5,oracle,random_k))
                idx = (selected[:,None]==ks).long().argmax(1)
                cur = preds[torch.arange(len(t),device=device),idx]; t=t+selected
                live=t<h; cur,t,z,a,mode=cur[live],t[live],z[live],a[live],mode[live]
            if (start//batch)%10==0: print(f'Label collection H={h}: {min(start+b,len(group))}/{len(group)} windows',flush=True)
    return TensorDataset(*(torch.cat(x) for x in buffers))


def train_selector(train_ds, val_ds, args, device, out):
    z,a,mask,y,valid = train_ds.tensors
    # Scale each head by training-set mean error so k=8 cannot dominate the loss.
    # Squared error in raw (scaled) space estimates the conditional arithmetic mean.
    model=ErrorEstimator(z.shape[-1],a.shape[-1],args.hidden).to(device)
    model.scale.copy_(((y*valid).sum(0)/valid.sum(0).clamp_min(1)).clamp_min(1e-8).to(device))
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-3)
    dl=DataLoader(train_ds,batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(args.seed))
    vl=DataLoader(val_ds,batch_size=args.batch_size)
    logs=[]; best=float('inf')
    for epoch in range(args.epochs):
        model.train(); total=n=0
        for batch in dl:
            z,a,m,y,v=[x.to(device) for x in batch]
            loss=((model.normalized(z,a,m)-y/model.scale).square()*v).sum()/v.sum()
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite training loss')
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
            total+=float(loss.detach())*int(v.sum()); n+=int(v.sum())
        model.eval(); vt=vn=0
        with torch.no_grad():
            for batch in vl:
                z,a,m,y,v=[x.to(device) for x in batch]
                vt+=float(((model.normalized(z,a,m)-y/model.scale).square()*v).sum()); vn+=int(v.sum())
        row=dict(epoch=epoch+1,train_loss=total/n,validation_loss=vt/vn); logs.append(row); print(row,flush=True)
        if row['validation_loss']<best:
            best=row['validation_loss']; atomic_save(model.state_dict(),out/'selector.pt')
    model.load_state_dict(torch.load(out/'selector.pt',map_location=device,weights_only=True)); model.eval()
    write_csv(out/'selector_training.csv',logs)
    # Diagnostics on selector-held-out training episodes, never on test data.
    ys=[]; predictions=[]; masks=[]
    with torch.no_grad():
        for z,a,m,y,v in vl:
            predictions.append(model(z.to(device),a.to(device),m.to(device)).cpu()); ys.append(y); masks.append(v)
    y=torch.cat(ys); pred=torch.cat(predictions); valid=torch.cat(masks)
    diagnostics=[]
    for j,k in enumerate(STRIDES):
        yy=y[valid[:,j],j]; pp=pred[valid[:,j],j]
        if not len(yy): continue
        corr=float(np.corrcoef(yy.numpy(),pp.numpy())[0,1]) if len(yy)>1 and yy.std(unbiased=False)>0 and pp.std(unbiased=False)>0 else None
        diagnostics.append(dict(stride=k,n=len(yy),mean_true_error=float(yy.mean()),mean_estimated_error=float(pp.mean()),mae=float((pp-yy).abs().mean()),rmse=float((pp-yy).square().mean().sqrt()),pearson_corr=corr))
    write_csv(out/'selector_validation.csv',diagnostics)
    return model


@torch.no_grad()
def rollout(models, initial, actions, horizon, method, param=None, selector=None, targets=None, schedule=None):
    """Deployable paths receive initial state/actions ONLY. Targets allowed for oracles only.
    No target scoring/CPU transfer inside fixed/random/learned rollout.
    """
    if method.startswith('oracle_') != (targets is not None): raise ValueError('Targets only for oracle')
    if method=='schedule' and (schedule is None or sum(schedule)!=horizon or any(k not in STRIDES for k in schedule)):
        raise ValueError('Invalid schedule')
    if len(actions)!=horizon: raise ValueError('Action length mismatch')
    current=initial; t=0; seq=[]; calls=0; selector_calls=0
    while t<horizon:
        feasible=[k for k in STRIDES if k<=horizon-t]
        if method=='schedule': k=schedule[len(seq)]
        elif method=='learned':
            chunk,mask=action_features(actions[None],torch.tensor([t],device=actions.device),torch.tensor([horizon-t],device=actions.device))
            e=selector(current[None],chunk,mask)
            k=int(choose(e,torch.tensor([horizon-t],device=actions.device),'power',param).item()); selector_calls+=1
        elif method.startswith('oracle_'):
            predictions={k:models[k](current[None],actions[None,t:t+k])[0] for k in feasible}
            errors=torch.stack([mse(predictions[k],targets[t+k]) if k in predictions else current.new_zeros(()) for k in STRIDES])[None]
            k=int(choose(errors,torch.tensor([horizon-t],device=actions.device),method.removeprefix('oracle_'),param).item())
            calls+=len(feasible); current=predictions[k]; seq.append(k); t+=k; continue
        else: raise ValueError(method)
        current=models[k](current[None],actions[None,t:t+k])[0]; calls+=1; seq.append(k); t+=k
    return current,seq,calls,selector_calls


def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)


def measure(models, selector, window, method, param, device, probe=None, schedule=None, timed=False):
    ep,st,h=window; z=ep['z'][st:st+h+1].to(device); a=ep['a'][st:st+h].to(device)
    kwargs=dict(method=method,param=param,selector=selector,schedule=schedule)
    if method.startswith('oracle_'): kwargs['targets']=z
    if timed: sync(device); tic=time.perf_counter()
    final,seq,calls,sc=rollout(models,z[0],a,h,**kwargs)
    if timed: sync(device); ms=(time.perf_counter()-tic)*1000
    else: ms=None
    err=float(mse(final,z[-1])); pos=None
    if not math.isfinite(err): raise FloatingPointError('Nonfinite rollout')
    if probe is not None and ep.get('xy') is not None:
        p=torch.cat([final.cpu(),torch.ones(1)])@probe
        pos=float(torch.linalg.vector_norm(p-ep['xy'][st+h].reshape(-1)))
        if not math.isfinite(pos): pos=None
    return dict(episode=ep['ep'],start=st,horizon=h,terminal_mse=err,position_error=pos,hops=len(seq),predictor_calls=calls,selector_calls=sc,rollout_ms=ms,strides=' '.join(map(str,seq)))


def param_label(p): return 'inf' if p==float('inf') else str(p)


def calibration(models,selector,ws,args,device,thresholds,out):
    """Pick best calibration MSE under selected-hop budget, never test data."""
    grid={'oracle_threshold':thresholds,'oracle_power':args.alphas,'learned':args.alphas}
    rows=[]; picked=[]
    for h in args.horizons:
        group=[w for w in ws if w[2]==h]
        for method,params in grid.items():
            points=[]
            for p in params:
                r=[measure(models,selector,w,method,p,device) for w in group]
                row=dict(horizon=h,method=method,param=param_label(p),mean_hops=float(np.mean([x['hops'] for x in r])),mean_mse=float(np.mean([x['terminal_mse'] for x in r])),windows=len(r)); rows.append(row); points.append((p,row))
                print('Calibration',row,flush=True)
            for divisor in args.budget_divisors:
                budget=h/divisor; eligible=[(p,r) for p,r in points if r['mean_hops']<=budget+1e-9]
                if not eligible: continue
                p,r=min(eligible,key=lambda x:(x[1]['mean_mse'],x[1]['mean_hops']))
                picked.append(dict(horizon=h,method=method,budget=budget,param=param_label(p),cal_mse=r['mean_mse'],cal_hops=r['mean_hops']))
    write_csv(out/'calibration.csv',rows); write_json(out/'operating_points.json',picked)
    return picked


def test_evaluation(models,selector,ws,points,args,device,probe,out):
    rng=np.random.default_rng(args.seed+19); rows=[]
    # Warm both the selector and each predictor; time full serial rollout, not target scoring.
    w=ws[0]
    for k in STRIDES:
        for _ in range(2): measure(models,selector,w,'schedule',None,device,schedule=[k]*(w[2]//k))
    for _ in range(3): measure(models,selector,w,'learned',0.5,device)
    for i,w in enumerate(ws):
        h=w[2]; jobs=[]
        for k in STRIDES: jobs.append((f'fixed{k}','schedule',None,None,[k]*(h//k)))
        for p in points:
            if p['horizon']==h: jobs.append((p['method'],p['method'],float(p['param']),p['budget'],None))
        rng.shuffle(jobs) # reduce systematic timing order bias
        for label,method,p,budget,schedule in jobs:
            r=measure(models,selector,w,method,p,device,probe,schedule,True)
            rows.append(dict(method=label,budget=budget,param=param_label(p),rep=0,**r))
            if method!='schedule':
                seq=list(map(int,r['strides'].split()))
                for rep in range(args.random_reps):
                    rr=measure(models,selector,w,'schedule',None,device,probe,rng.permutation(seq).tolist(),True)
                    rows.append(dict(method=f'random_{label}',budget=budget,param=param_label(p),rep=rep,**rr))
        if (i+1)%25==0: print(f'Test windows: {i+1}/{len(ws)}',flush=True)
    write_csv(out/'test_rollouts.csv',rows)
    summarize(rows,out,args.seed)


def summarize(rows,out,seed):
    groups={}
    for r in rows: groups.setdefault((r['horizon'],r['method'],r['budget'],r['param']),[]).append(r)
    summary=[]; comparisons=[]; rng=np.random.default_rng(seed+77)
    for (h,m,b,p),rs in groups.items():
        # Collapse random repetitions per window, then weight windows equally for point estimates.
        by={}
        for r in rs: by.setdefault((r['episode'],r['start']),[]).append(r)
        def mean(key):
            vals=[np.mean([r[key] for r in rr if r[key] is not None]) for rr in by.values() if any(r[key] is not None for r in rr)]
            return float(np.mean(vals)) if vals else None
        summary.append(dict(horizon=h,method=m,budget=b,param=p,windows=len(by),episodes=len(set(k[0] for k in by)),terminal_mse=mean('terminal_mse'),position_error=mean('position_error'),hops=mean('hops'),predictor_calls=mean('predictor_calls'),selector_calls=mean('selector_calls'),mean_rollout_ms=mean('rollout_ms')))
        if m not in ('learned','oracle_power','oracle_threshold'): continue
        rand=groups.get((h,'random_'+m,b,p),[]); rb={}
        for r in rand: rb.setdefault((r['episode'],r['start']),[]).append(r)
        if set(rb)!=set(by): raise ValueError('Unmatched randomized control')
        dif={}
        for key,rr in by.items():
            delta=np.mean([r['terminal_mse'] for r in rb[key]])-np.mean([r['terminal_mse'] for r in rr]); dif.setdefault(key[0],[]).append(delta)
        # Episode cluster bootstrap preserves variable window counts.
        ds=np.array([sum(x) for x in dif.values()]); ns=np.array([len(x) for x in dif.values()]); ix=rng.integers(0,len(ds),size=(2000,len(ds)))
        bs=ds[ix].sum(1)/ns[ix].sum(1)
        comparisons.append(dict(horizon=h,method=m,budget=b,param=p,random_minus_method_mse=float(ds.sum()/ns.sum()),ci_low=float(np.quantile(bs,.025)),ci_high=float(np.quantile(bs,.975)),episodes=len(ds)))
    write_csv(out/'summary.csv',summary)
    if comparisons: write_csv(out/'paired_random.csv',comparisons)
    render(summary,out)


def render(rows,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import html
    images=[]
    for metric in ('hops','mean_rollout_ms'):
        fig,axes=plt.subplots(1,len(set(r['horizon'] for r in rows)),figsize=(5*len(set(r['horizon'] for r in rows)),4),squeeze=False)
        for ax,h in zip(axes[0],sorted(set(r['horizon'] for r in rows))):
            group=[r for r in rows if r['horizon']==h]
            for name in sorted(set(r['method'] for r in group)):
                if metric=='mean_rollout_ms' and not (name=='learned' or name.startswith('fixed')): continue # random schedules are precomputed controls
                p=sorted([r for r in group if r['method']==name],key=lambda r:r[metric]); ax.plot([r[metric] for r in p],[r['terminal_mse'] for r in p],marker='o',label=name)
            ax.set(title=f'H={h}',xlabel=metric,ylabel='Terminal L2 MSE'); ax.grid(alpha=.2); ax.legend(fontsize=7)
        fig.tight_layout(); path=out/f'{metric}.png'; fig.savefig(path,dpi=140); plt.close(fig); images.append(path)
    fields=list(rows[0]); table='<table><tr>'+''.join(f'<th>{html.escape(k)}</th>' for k in fields)+'</tr>'
    for r in rows: table+='<tr>'+''.join(f'<td>{html.escape(format(r[k],".5g") if isinstance(r[k],float) else str(r[k]))}</td>' for k in fields)+'</tr>'
    table+='</table>'
    config=json.loads((out/'config.json').read_text()) if (out/'config.json').exists() else {}
    (out/'report.html').write_text('<!doctype html><meta charset=utf-8><title>Learned adaptive H-JEPA</title><style>body{font:15px system-ui;margin:32px;max-width:1300px}img{max-width:100%}td,th{padding:5px;border:1px solid #ccc}table{border-collapse:collapse}pre{white-space:pre-wrap}</style><h1>Experiment 2 — Learned adaptive stride selection</h1><p>Offline prediction; learned method has no future targets. Oracle hop counts are counterfactual; latency plot includes only deployable fixed/learned policies; randomized controls time the precomputed schedule only. Timing is single-window serial rollout, including selector, not planning or environment latency.</p><p>Test status: '+html.escape(str(config.get('test_status','synthetic')))+ '</p>'+''.join('<img src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">' for p in images)+table)


def limit_eps(episodes,n,seed):
    rng=np.random.default_rng(seed)
    return [episodes[i] for i in rng.permutation(len(episodes))[:n or len(episodes)]]


def fresh_test_plan(args,meta,checkpoint):
    """Preflight before expensive training: choose IDs without reading observations."""
    import h5py, hdf5plugin  # noqa
    path=args.new_test_file or args.val_file or Path(meta['val_file'])
    if not path.is_file(): raise FileNotFoundError(f'Test dataset not found: {path}')
    if args.new_test_file:
        if path.resolve() in {Path(meta['val_file']).resolve(),Path(meta['train_file']).resolve()}:
            raise ValueError('--new-test-file must be independently collected, not original train/val')
        excluded=set() # separate dataset namespace; operator must verify no trajectory overlap
    else:
        if path.stat().st_size!=meta['val_stat'][0]:
            raise ValueError('Validation file size differs from original; --val-file must point to original dataset')
        excluded=set(meta['cal_ids'])|set(meta['test_ids'])
    if sha256(checkpoint)!=meta['checkpoint_sha256']: raise ValueError('Backbone checkpoint hash mismatch')
    normalizer=checkpoint.parent/'normalizer.pt'
    if sha256(normalizer)!=meta['normalizer_sha256']: raise ValueError('Normalizer hash mismatch')
    with h5py.File(path,'r') as f:
        lengths=f['ep_len'][:]
        eligible=[int(i) for i in np.flatnonzero(lengths>=max(args.horizons)*meta['frameskip']+1) if int(i) not in excluded]
    ids=np.random.default_rng(args.split_seed+91).permutation(eligible)[:args.test_episodes]
    if len(ids)<args.test_episodes: raise ValueError(f'Only {len(ids)} unused eligible episodes; reduce --test-episodes, provide --new-test-file, or explicitly run exploratory --reuse-old-test. Do not silently reuse old test.')
    return path,ids


def fresh_test(plan,args,meta,checkpoint,device):
    path,ids=plan
    wm=torch.load(checkpoint,map_location=device,weights_only=False).eval().requires_grad_(False)
    norm=torch.load(checkpoint.parent/'normalizer.pt',map_location='cpu',weights_only=False)
    data=extract(path,ids,wm,norm,device,meta['frameskip'],args.encode_batch)
    del wm
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True,help='Experiment 1 seed directory (cache, checkpoints, config.json)')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,help='Original full backbone object checkpoint, required for fresh test extraction if stored path changed')
    p.add_argument('--config',type=Path,help='Original H-JEPA config.yaml (must match stored hash)')
    p.add_argument('--val-file',type=Path,help='Relocated ORIGINAL official validation HDF5 (same contents)')
    p.add_argument('--new-test-file',type=Path,help='Independently collected FourRoom HDF5; operator certifies no overlap with prior training or evaluation trajectories')
    p.add_argument('--reuse-old-test',action='store_true',help='Exploratory only: use previously inspected test episodes; default is fresh episodes')
    p.add_argument('--seed',type=int,default=None); p.add_argument('--split-seed',type=int,default=2026)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--train-episodes',type=int,default=0,help='0=all remaining cached training episodes')
    p.add_argument('--selector-val-episodes',type=int,default=50)
    p.add_argument('--cal-episodes',type=int,default=0,help='0=all cached calibration episodes')
    p.add_argument('--test-episodes',type=int,default=50)
    p.add_argument('--horizons',nargs='+',type=int,default=[8,16,32]); p.add_argument('--budget-divisors',nargs='+',type=int,default=[2,4,8])
    p.add_argument('--alphas',nargs='+',type=float,default=[-1,0,.25,.5,.75,1,1.5,2,3,float('inf')])
    p.add_argument('--train-windows',type=int,default=2); p.add_argument('--eval-windows',type=int,default=2)
    p.add_argument('--collect-batch',type=int,default=128); p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--epochs',type=int,default=12); p.add_argument('--hidden',type=int,default=128); p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--random-reps',type=int,default=3); p.add_argument('--encode-batch',type=int,default=64)
    args=p.parse_args()
    if sum(bool(x) for x in (args.reuse_old_test,args.val_file,args.new_test_file))>1: p.error('Choose one test data mode')
    if any(h<8 or h%8 for h in args.horizons) or len(set(args.horizons))!=len(args.horizons): p.error('Horizons must be unique positive multiples of 8')
    if any(d not in STRIDES for d in args.budget_divisors) or len(set(args.budget_divisors))!=len(args.budget_divisors): p.error('Budget divisors must be distinct strides 1,2,4,8')
    if min(args.train_episodes,args.cal_episodes)<0 or min(args.selector_val_episodes,args.test_episodes,args.train_windows,args.eval_windows,args.collect_batch,args.batch_size,args.epochs,args.hidden,args.random_reps,args.encode_batch)<1 or not math.isfinite(args.lr) or args.lr<=0: p.error('Invalid sizes or LR')
    if any(math.isnan(a) or a==float('-inf') or (math.isfinite(a) and abs(a)>20) for a in args.alphas): p.error('Alphas must be in [-20,20] or +inf')
    args.alphas=sorted(set(args.alphas+[float('inf')]))
    source=args.source.resolve(); out=args.out.resolve()
    if out==source or source in out.parents: p.error('--out must be separate from original experiment directory')
    if out.exists() and any(out.iterdir()): p.error('Use a new/empty output directory (no accidental overwrite)')
    cfg_record=json.loads((source/'config.json').read_text()); meta=cfg_record['provenance']
    if args.seed is None: args.seed=int(cfg_record['args']['seed'])
    checkpoint=args.checkpoint or Path(meta['checkpoint'])
    config=args.config or (Path(cfg_record['args']['config']) if cfg_record['args'].get('config') and args.checkpoint is None else checkpoint.parent/'config.yaml')
    if sha256(config)!=meta['config_sha256']: raise ValueError('Original config.yaml hash mismatch')
    device=torch.device(args.device); seed_all(args.seed)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import stable_worldmodel  # native checkpoint imports
    from omegaconf import OmegaConf
    if not OmegaConf.has_resolver('eval'): OmegaConf.register_new_resolver('eval',eval) # trusted config only
    cfg=OmegaConf.load(config)
    cached=torch.load(source/'cache'/'embeddings.pt',map_location='cpu',weights_only=True)
    if cached['meta']!=meta: raise ValueError('Cache metadata differs from experiment config')
    for key in ('train','cal','test'):
        ids=[e['ep'] for e in cached[key]]
        if ids!=meta[key+'_ids'] or len(set(ids))!=len(ids): raise ValueError('Cache episode IDs mismatch')
    if set(meta['cal_ids'])&set(meta['test_ids']): raise ValueError('Overlapping old calibration/test episodes')
    pool=limit_eps(cached['train'],0,args.split_seed+11)
    if len(pool)<=args.selector_val_episodes: raise ValueError('Need additional selector training episodes')
    sel_val=pool[:args.selector_val_episodes]; train=pool[args.selector_val_episodes:][:args.train_episodes or len(pool)]
    cal=limit_eps(cached['cal'],args.cal_episodes,args.split_seed+12)
    # Preflight eligibility now; extract observations only AFTER calibration is frozen.
    plan=None if args.reuse_old_test else fresh_test_plan(args,meta,checkpoint)
    models=make_models(cfg,device,args.seed)
    weight_hashes={}
    for k,m in models.items():
        file=source/'checkpoints'/f'predictor_k{k}.pt'; weight_hashes[str(k)]=sha256(file)
        m.load_state_dict(torch.load(file,map_location=device,weights_only=True),strict=True); m.eval().requires_grad_(False)
    probe_file=source/'checkpoints'/'position_probe.pt'
    probe=torch.load(probe_file,map_location='cpu',weights_only=True) if probe_file.exists() else None
    thresholds=[float(x) for x in json.loads((source/'results'/'thresholds.json').read_text())]
    thresholds=sorted(set(thresholds+[0.,float('inf')]))
    out.mkdir(parents=True,exist_ok=True)
    record=dict(args={k:[param_label(x) for x in v] if k=='alphas' else str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},source=str(source),source_provenance=meta,predictor_sha256=weight_hashes,cache_sha256=sha256(source/'cache'/'embeddings.pt'),selector_train_ids=[e['ep'] for e in train],selector_validation_ids=[e['ep'] for e in sel_val],cal_ids=[e['ep'] for e in cal],test_status='exploratory previously inspected episodes' if args.reuse_old_test else ('independent test file (operator attests no overlap)' if args.new_test_file else 'unused official-validation episodes (not necessarily unseen by pretrained backbone)'),config_path=str(config),selector_code_sha256=sha256(Path(__file__)))
    if plan is not None:
        record['test_file']=str(plan[0].resolve()); record['planned_test_ids']=plan[1].tolist()
        record['test_file_stat']=[plan[0].stat().st_size,plan[0].stat().st_mtime_ns]
    write_json(out/'config.json',record)
    print('Collecting labels; predictor heads remain frozen.',flush=True)
    td=collect(models,windows(train,args.horizons,args.train_windows,args.split_seed+20),args.collect_batch,args.seed,device)
    vd=collect(models,windows(sel_val,args.horizons,args.train_windows,args.split_seed+21),args.collect_batch,args.seed+1,device)
    print(f'Selector training states: {len(td)}; validation states: {len(vd)}',flush=True)
    selector=train_selector(td,vd,args,device,out); del td,vd
    record['selector_dimensions']=dict(state_dim=train[0]['z'].shape[-1],action_dim=train[0]['a'].shape[-1],hidden=args.hidden,parameters=sum(p.numel() for p in selector.parameters()))
    record['selector_sha256']=sha256(out/'selector.pt'); write_json(out/'config.json',record)
    cw=windows(cal,args.horizons,args.eval_windows,args.split_seed+22)
    points=calibration(models,selector,cw,args,device,thresholds,out)
    record['operating_points_sha256']=sha256(out/'operating_points.json')
    if args.reuse_old_test:
        test=limit_eps(cached['test'],args.test_episodes,args.split_seed+23)
    else:
        if [plan[0].stat().st_size,plan[0].stat().st_mtime_ns]!=record['test_file_stat']: raise ValueError('Test file changed after preflight')
        test=fresh_test(plan,args,meta,checkpoint,device)
    record['test_ids']=[e['ep'] for e in test]; write_json(out/'config.json',record)
    tw=windows(test,args.horizons,args.eval_windows,args.split_seed+24)
    test_evaluation(models,selector,tw,points,args,device,probe,out)
    print(f'Report: {out / "report.html"}',flush=True)


if __name__=='__main__': main()
