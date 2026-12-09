"""Experiment 3: self-supervised rollout-aware stride selection (frozen predictors).
Run from h_jepa/. Requires Experiment 1 and 2 files and artifacts.
"""
import argparse
import base64
import csv
import html
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
import learned as old
from core import STRIDES, mse
from run import make_models, seed_all, sha256, atomic_save


def tail(a, t, h, width):
    """Known action suffix only, zero padded to width; h is window endpoint."""
    offset = torch.arange(width, device=a.device)[None]
    valid = t[:, None] + offset < h
    idx = (t[:, None] + offset).clamp(max=a.shape[1]-1)
    return a[torch.arange(len(a), device=a.device)[:, None], idx].masked_fill(~valid[..., None], 0), valid


class RolloutSelector(nn.Module):
    def __init__(self, d, ad, width, hidden=64, action_dim=8, dropout=.1):
        super().__init__()
        self.width = width
        self.action_proj = nn.Linear(ad, action_dim, bias=False)
        self.net = nn.Sequential(nn.Linear(d+width*(action_dim+1)+2, hidden), nn.LayerNorm(hidden),
                                 nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden),
                                 nn.SiLU(), nn.Dropout(dropout), nn.Linear(hidden, len(STRIDES)))
        self.register_buffer('error_scale', torch.ones(()))

    def forward(self, z, a, mask, lam):
        # Project each action with shared weights, preserving order. No future states.
        x = self.action_proj(a).flatten(1)
        remaining = mask.sum(1).float()/self.width
        return self.net(torch.cat([z,x,mask.float(),remaining[:,None],torch.log1p(lam)[:,None]],1))


def pick(scores, remaining):
    ks = torch.tensor(STRIDES, device=scores.device)
    scores = scores.masked_fill(ks[None] > remaining[:,None], float('inf'))
    return ks[len(STRIDES)-1-scores.flip(1).argmin(1)]


def fixed_choice(remaining, cap):
    ks = torch.tensor(STRIDES, device=remaining.device)
    return torch.where((ks[None]<=remaining[:,None]) & (ks[None]<=cap), ks, 0).max(1).values


@torch.no_grad()
def advance(models, cur, a, t, selected):
    result = torch.empty_like(cur)
    for k in STRIDES:
        ix = torch.where(selected == k)[0]
        if len(ix):
            ai = t[ix,None] + torch.arange(k,device=t.device)[None]
            result[ix] = models[k](cur[ix],a[ix[:,None],ai])
    return result


@torch.no_grad()
def branch_targets(models, cur, a, t, h, terminal, caps):
    """For each feasible first stride, finish to same endpoint under fixed-cap policies.
    Returns [B,K,C] terminal MSE/hops and [B,K] validity. No future reinjection.
    The cost target is the best of these finite continuations for each lambda, NOT optimal Q.
    """
    B=len(t); device=t.device; C=len(caps)
    errors=cur.new_zeros((B,len(STRIDES),C)); hops=torch.zeros_like(errors)
    valid=torch.tensor(STRIDES,device=device)[None] <= (h-t)[:,None]
    for j,k in enumerate(STRIDES):
        ix=torch.where(valid[:,j])[0]
        if not len(ix): continue
        first=advance(models,cur[ix],a[ix],t[ix],torch.full_like(t[ix],k))
        # Batch all continuation caps for this first stride together.
        ids=ix.repeat_interleave(C); ci=torch.arange(C,device=device).repeat(len(ix))
        cap=torch.tensor(caps,device=device)[ci,None]
        pos=t[ids]+k; state=first.repeat_interleave(C,dim=0); n=torch.ones_like(pos)
        while len(pos):
            done=pos==h
            if done.any():
                errors[ids[done],j,ci[done]]=mse(state[done],terminal[ids[done]])
                hops[ids[done],j,ci[done]]=n[done].float()
            live=~done
            pos,state,n,ids,ci,cap=pos[live],state[live],n[live],ids[live],ci[live],cap[live]
            if not len(pos): break
            kk=fixed_choice(h-pos,cap)
            state=advance(models,state,a[ids],pos,kk); pos=pos+kk; n=n+1
    if not torch.isfinite(errors).all(): raise FloatingPointError('Nonfinite rollout target')
    return errors,hops,valid


def stack_windows(ws, device):
    return (torch.stack([ep['z'][st:st+h+1] for ep,st,h in ws]).to(device),
            torch.stack([ep['a'][st:st+h] for ep,st,h in ws]).to(device))


@torch.no_grad()
def collect(models, local, ws, args, device, seed):
    """Diverse actual/predicted states: fixed, uniform random, local selector, teacher-reset.
    Subsample intermediate states (every label_every decisions), keep initial states.
    """
    rng=torch.Generator(device=device).manual_seed(seed); buffers=[[] for _ in range(6)]
    width=max(args.horizons)
    for h in args.horizons:
        group=[w for w in ws if w[2]==h]
        for start in range(0,len(group),args.collect_batch):
            z,a=stack_windows(group[start:start+args.collect_batch],device)
            mode=(torch.arange(start,start+len(z),device=device)+seed)%7
            t=torch.zeros(len(z),dtype=torch.long,device=device); cur=z[:,0]; step=0
            while len(t):
                cur=torch.where((mode==6)[:,None],z[torch.arange(len(t),device=device),t],cur)
                if step%args.label_every==0:
                    err,n,v=branch_targets(models,cur,a,t,h,z[:,-1],args.continuation_caps)
                    acts,mask=tail(a,t,h,width)
                    if not torch.isfinite(acts.half()).all(): raise FloatingPointError('Action features outside float16 storage range')
                    for buf,x in zip(buffers,(cur,acts.half(),mask,err,n,v)): buf.append(x.cpu())
                ks=torch.tensor(STRIDES,device=device); valid=ks[None]<= (h-t)[:,None]
                rand=ks[torch.rand(valid.shape,device=device,generator=rng).masked_fill(~valid,-1).argmax(1)]
                fixed=fixed_choice(h-t,ks[mode.clamp(max=3),None])
                chunk,mask=old.action_features(a,t,h-t)
                loc=old.choose(local(cur,chunk,mask),h-t,'power',.5)
                k=torch.where(mode<4,fixed,torch.where(mode==5,loc,rand))
                cur=advance(models,cur,a,t,k); t=t+k; step+=1
                live=t<h; cur,t,z,a,mode=cur[live],t[live],z[live],a[live],mode[live]
            if (start//args.collect_batch)%5==0:
                print(f'Rollout targets H={h}: {min(start+args.collect_batch,len(group))}/{len(group)} windows',flush=True)
    return TensorDataset(*(torch.cat(x) for x in buffers))


def regrets(err,hops,valid,lam,scale):
    # Min over a small finite continuation family; optimistic approximate target.
    cost=(err/scale+lam[:,None,None]*hops).min(-1).values
    best=cost.masked_fill(~valid,float('inf')).min(1,keepdim=True).values
    return (cost-best).masked_fill(~valid,0)


def loss_fn(scores,target,valid,rank_weight):
    # Relative regret regression + gap-weighted pairwise logistic loss.
    pred=scores-scores.masked_fill(~valid,float('inf')).min(1,keepdim=True).values
    reg=(F.smooth_l1_loss(pred,target,reduction='none')*valid).sum()/valid.sum()
    delta=target[:,:,None]-target[:,None,:]
    pd= scores[:,:,None]-scores[:,None,:]
    pairs=valid[:,:,None]&valid[:,None,:]&(delta>1e-6)
    weights=delta.clamp(0,2)*pairs
    rank=(F.softplus(-pd)*weights).sum()/weights.sum().clamp_min(1)
    return reg+rank_weight*rank


@torch.no_grad()
def batch_rollout(models,z,a,h,method,param,selector,local,schedule=None):
    """Batched calibration/validation only. Serial timing is separate."""
    device=z.device; B=len(z); ids=torch.arange(B,device=device); t=torch.zeros(B,dtype=torch.long,device=device)
    cur=z[:,0]; final=torch.empty_like(cur); hops=torch.zeros(B,device=device); step=0
    while len(ids):
        aa=a[ids]
        if method=='mixed' or method=='fixed': k=torch.full_like(t,schedule[step])
        elif method=='rollout_aware':
            if math.isinf(param): k=fixed_choice(h-t,8)
            else:
                chunk,mask=tail(aa,t,h,selector.width)
                k=pick(selector(cur,chunk,mask,cur.new_full((len(t),),param)),h-t)
        elif method=='learned':
            chunk,mask=old.action_features(aa,t,h-t); k=old.choose(local(cur,chunk,mask),h-t,'power',param)
        elif method.startswith('oracle_'):
            err,preds,_=old.candidates(models,z[ids],aa,cur,t,h)
            k=old.choose(err,h-t,method.removeprefix('oracle_'),param)
            ix=(k[:,None]==torch.tensor(STRIDES,device=device)).long().argmax(1)
            cur=preds[torch.arange(len(t),device=device),ix]
        else: raise ValueError(method)
        if not method.startswith('oracle_'): cur=advance(models,cur,aa,t,k)
        t=t+k; hops[ids]+=1; step+=1
        done=t==h; final[ids[done]]=cur[done]; live=~done
        cur,t,ids=cur[live],t[live],ids[live]
    error=mse(final,z[:,-1])
    if not torch.isfinite(error).all(): raise FloatingPointError('Nonfinite batched rollout')
    return error,hops


def batched_metrics(models,ws,method,p,selector,local,args,device,schedule=None):
    es=[]; ns=[]
    for i in range(0,len(ws),args.collect_batch):
        g=ws[i:i+args.collect_batch]; z,a=stack_windows(g,device)
        e,n=batch_rollout(models,z,a,g[0][2],method,p,selector,local,schedule)
        es.extend(e.cpu().tolist()); ns.extend(n.cpu().tolist())
    return float(np.mean(es)),float(np.mean(ns))


def train_selector(models,local,td,vd,vw,args,device,out):
    z,a,_,err,_,valid=td.tensors
    model=RolloutSelector(z.shape[-1],a.shape[-1],max(args.horizons),args.hidden,args.action_dim,args.dropout).to(device)
    model.error_scale.copy_(err[valid].mean().clamp_min(1e-8).to(device))
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
    dl=DataLoader(td,batch_size=args.batch_size,shuffle=True,generator=torch.Generator().manual_seed(args.seed))
    vl=DataLoader(vd,batch_size=args.batch_size)
    lam_grid=torch.tensor(args.lambdas,device=device); best=float('inf'); logs=[]
    # Checkpoint on actual validation rollout objective, at fixed lambda grid.
    validation_lams=sorted(set([args.lambdas[0],args.lambdas[len(args.lambdas)//2],args.lambdas[-1]]))
    # Precompute training-only constant regret baseline, for diagnostics per lambda.
    const=[]
    for lam in args.lambdas:
        _,_,_,e,n,v=td.tensors
        y=regrets(e,n,v,e.new_full((len(e),),lam),model.error_scale.cpu())
        const.append((y*v).sum(0)/v.sum(0).clamp_min(1))
    for epoch in range(args.epochs):
        model.train(); total=cnt=0
        for zz,aa,mask,e,n,v in dl:
            zz,aa,mask,e,n,v=[x.to(device) for x in (zz,aa,mask,e,n,v)]; aa=aa.float()
            lam=lam_grid[torch.randint(len(lam_grid),(len(zz),),device=device)]
            y=regrets(e,n,v,lam,model.error_scale)
            loss=loss_fn(model(zz,aa,mask,lam),y,v,args.rank_weight)
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite selector loss')
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
            total+=float(loss.detach())*len(zz); cnt+=len(zz)
        model.eval(); vt=vn=0; costs=[]
        with torch.no_grad():
            for zz,aa,mask,e,n,v in vl:
                zz,aa,mask,e,n,v=[x.to(device) for x in (zz,aa,mask,e,n,v)]
                for lam0 in validation_lams:
                    lam=zz.new_full((len(zz),),lam0); y=regrets(e,n,v,lam,model.error_scale)
                    vt+=float(loss_fn(model(zz,aa.float(),mask,lam),y,v,args.rank_weight))*len(zz); vn+=len(zz)
            for h in args.horizons:
                group=[w for w in vw if w[2]==h]
                for lam in validation_lams:
                    e,n=batched_metrics(models,group,'rollout_aware',lam,model,local,args,device)
                    costs.append(e/float(model.error_scale)+lam*n)
        score=float(np.mean(costs)); row=dict(epoch=epoch+1,train_loss=total/cnt,validation_loss=vt/vn,validation_rollout_cost=score)
        logs.append(row); print(row,flush=True)
        if score<best: best=score; atomic_save(model.state_dict(),out/'selector.pt')
    model.load_state_dict(torch.load(out/'selector.pt',map_location=device,weights_only=True)); model.eval()
    old.write_csv(out/'selector_training.csv',logs)
    diag=[]
    with torch.no_grad():
        for i,l in enumerate(args.lambdas):
            hits=base_hits=total=0; regret=base_regret=0.
            for zz,aa,m,e,n,v in vl:
                zz,aa,m,e,n,v=[x.to(device) for x in (zz,aa,m,e,n,v)]; lam=zz.new_full((len(zz),),l)
                y=regrets(e,n,v,lam,model.error_scale); scores=model(zz,aa.float(),m,lam)
                remaining=m.sum(1); ks=torch.tensor(STRIDES,device=device)
                for isbase,s in [(False,scores),(True,const[i].to(device)[None].expand_as(scores))]:
                    k=pick(s,remaining); ix=(k[:,None]==ks).long().argmax(1); r=y[torch.arange(len(y),device=device),ix]
                    if isbase: base_hits+=int((r<1e-6).sum()); base_regret+=float(r.sum())
                    else: hits+=int((r<1e-6).sum()); regret+=float(r.sum())
                total+=len(y)
            diag.append(dict(lam=l,states=total,optimal_choice_rate=hits/total,constant_choice_rate=base_hits/total,mean_regret=regret/total,constant_mean_regret=base_regret/total))
    old.write_csv(out/'selector_validation.csv',diag)
    return model


def schedule_library(h,seed,reps):
    """State-independent candidate schedules at EVERY attainable hop count.
    Split dyadic strides, include sorted and random orders; no test access.
    """
    rng=np.random.default_rng(seed+h); schedules=set()
    for _ in range(reps):
        seq=[8]*(h//8)
        while True:
            schedules.add(tuple(seq)); schedules.add(tuple(sorted(seq))); schedules.add(tuple(sorted(seq,reverse=True)))
            if all(k==1 for k in seq): break
            i=int(rng.choice([j for j,k in enumerate(seq) if k>1])); k=seq[i]//2
            seq[i:i+1]=[k,k]; rng.shuffle(seq)
    for k in STRIDES: schedules.add(tuple([k]*(h//k)))
    return sorted(schedules,key=lambda s:(len(s),s))


def calibrate(models,selector,local,ws,args,device,thresholds,out):
    rows=[]; picked=[]
    for h in args.horizons:
        group=[w for w in ws if w[2]==h]
        grid={'oracle_threshold':thresholds,'oracle_power':args.alphas,'learned':args.alphas,
              'rollout_aware':args.lambdas+[float('inf')], 'mixed':schedule_library(h,args.split_seed,args.mix_reps)}
        for method,params in grid.items():
            points=[]
            for p in params:
                sched=list(p) if method=='mixed' else None
                e,n=batched_metrics(models,group,method,None if sched else p,selector,local,args,device,sched)
                label=' '.join(map(str,sched)) if sched else old.param_label(p)
                row=dict(horizon=h,method=method,param=label,mean_hops=n,mean_mse=e,windows=len(group)); rows.append(row); points.append(row)
            for divisor in args.budget_divisors:
                budget=h/divisor; eligible=[r for r in points if r['mean_hops']<=budget+1e-9]
                if not eligible: raise RuntimeError(f'No feasible calibration point: {method} H={h} budget={budget}')
                r=min(eligible,key=lambda x:(x['mean_mse'],x['mean_hops'],x['param']))
                picked.append(dict(horizon=h,method=method,budget=budget,param=r['param'],cal_mse=r['mean_mse'],cal_hops=r['mean_hops']))
            print(f'Calibration H={h}: {method}, {len(points)} candidates',flush=True)
    old.write_csv(out/'calibration.csv',rows); old.write_json(out/'operating_points.json',picked)
    return picked


@torch.no_grad()
def rollout(models,initial,actions,h,selector,lam):
    """Deployable serial path: no targets argument; exactly one predictor per hop."""
    if len(actions)!=h: raise ValueError('Action length mismatch')
    cur=initial; t=0; seq=[]; sc=0
    while t<h:
        remaining=h-t
        if math.isinf(lam): k=max(k for k in STRIDES if k<=remaining) # explicit fixed baseline, no selector call
        else:
            chunk=F.pad(actions[t:],(0,0,0,selector.width-remaining))[None]
            mask=torch.arange(selector.width,device=actions.device)[None]<remaining
            scores=selector(cur[None],chunk,mask,cur.new_full((1,),lam))
            k=int(pick(scores,torch.tensor([remaining],device=actions.device)).item()); sc+=1
        cur=models[k](cur[None],actions[None,t:t+k])[0]; seq.append(k); t+=k
    return cur,seq,len(seq),sc


def measure(models,selector,local,w,method,p,device,probe=None,schedule=None,timed=True):
    if method!='rollout_aware':
        return old.measure(models,local,w,method,p,device,probe,schedule,timed)
    ep,st,h=w; z=ep['z'][st:st+h+1].to(device); a=ep['a'][st:st+h].to(device)
    if timed: old.sync(device); tic=time.perf_counter()
    final,seq,calls,sc=rollout(models,z[0],a,h,selector,p)
    if timed: old.sync(device); ms=(time.perf_counter()-tic)*1000
    else: ms=None
    err=float(mse(final,z[-1])); pos=None
    if not math.isfinite(err): raise FloatingPointError('Nonfinite rollout')
    if probe is not None and ep.get('xy') is not None:
        pos=float(torch.linalg.vector_norm(torch.cat([final.cpu(),torch.ones(1)])@probe-ep['xy'][st+h].reshape(-1)))
        if not math.isfinite(pos): pos=None
    return dict(episode=ep['ep'],start=st,horizon=h,terminal_mse=err,position_error=pos,hops=len(seq),predictor_calls=calls,selector_calls=sc,rollout_ms=ms,strides=' '.join(map(str,seq)))


def evaluate(models,selector,local,ws,points,args,device,probe,out):
    rng=np.random.default_rng(args.seed+19); rows=[]; w=ws[0]
    for k in STRIDES:
        for _ in range(2): measure(models,selector,local,w,'schedule',None,device,schedule=[k]*(w[2]//k))
    for method in ('learned','rollout_aware'):
        for _ in range(3): measure(models,selector,local,w,method,.5,device)
    for i,w in enumerate(ws):
        h=w[2]; jobs=[(f'fixed{k}','schedule','None',None,[k]*(h//k)) for k in STRIDES]
        for p in points:
            if p['horizon']!=h: continue
            m=p['method']; label=p['param']; jobs.append((m,'schedule' if m=='mixed' else m,label,p['budget'],list(map(int,label.split())) if m=='mixed' else None))
        rng.shuffle(jobs)
        for label,method,p,budget,schedule in jobs:
            value=None if method=='schedule' else float(p)
            r=measure(models,selector,local,w,method,value,device,probe,schedule)
            rows.append(dict(method=label,budget=budget,param=p,rep=0,**r))
            if method!='schedule':
                seq=list(map(int,r['strides'].split()))
                for rep in range(args.random_reps):
                    rr=measure(models,selector,local,w,'schedule',None,device,probe,rng.permutation(seq).tolist())
                    rows.append(dict(method='random_'+label,budget=budget,param=p,rep=rep,**rr))
        if (i+1)%25==0: print(f'Test windows {i+1}/{len(ws)}',flush=True)
    old.write_csv(out/'test_rollouts.csv',rows); summarize(rows,out,args.seed)


def summarize(rows,out,seed):
    groups={}; rng=np.random.default_rng(seed+77)
    for r in rows: groups.setdefault((r['horizon'],r['method'],r['budget'],r['param']),{}).setdefault((r['episode'],r['start']),[]).append(r)
    summary=[]; paired=[]
    for (h,m,b,p),by in groups.items():
        def mean(key):
            vals=[np.mean([r[key] for r in rr if r[key] is not None]) for rr in by.values() if any(r[key] is not None for r in rr)]
            return float(np.mean(vals)) if vals else None
        summary.append(dict(horizon=h,method=m,budget=b,param=p,windows=len(by),episodes=len(set(k[0] for k in by)),terminal_mse=mean('terminal_mse'),position_error=mean('position_error'),hops=mean('hops'),predictor_calls=mean('predictor_calls'),selector_calls=mean('selector_calls'),mean_rollout_ms=mean('rollout_ms')))
        if m not in ('learned','rollout_aware','oracle_power','oracle_threshold'): continue
        rb=groups[(h,'random_'+m,b,p)]
        if set(rb)!=set(by): raise ValueError('Unmatched random')
        for key,rr in by.items():
            seq=sorted(map(int,rr[0]['strides'].split()))
            if any(sorted(map(int,r['strides'].split()))!=seq for r in rb[key]): raise ValueError('Random stride composition mismatch')
        dif={}
        for key,rr in by.items():
            delta=np.mean([r['terminal_mse'] for r in rb[key]])-np.mean([r['terminal_mse'] for r in rr]); dif.setdefault(key[0],[]).append(delta)
        ds=np.array([sum(x) for x in dif.values()]); ns=np.array([len(x) for x in dif.values()]); ix=rng.integers(0,len(ds),size=(5000,len(ds)))
        bs=ds[ix].sum(1)/ns[ix].sum(1)
        paired.append(dict(horizon=h,method=m,budget=b,param=p,random_minus_method_mse=float(ds.sum()/ns.sum()),ci_low=float(np.quantile(bs,.025)),ci_high=float(np.quantile(bs,.975)),episodes=len(ds)))
    old.write_csv(out/'summary.csv',summary); old.write_csv(out/'paired_random.csv',paired)
    dist=[]
    for (h,m,b,p),by in groups.items():
        counts={k:0. for k in STRIDES}
        for rr in by.values():
            for r in rr:
                seq=list(map(int,r['strides'].split()))
                if sum(seq)!=h or len(seq)!=r['hops'] or any(k not in STRIDES for k in seq): raise ValueError('Invalid saved schedule')
                for k in seq: counts[k]+=1/len(rr)
        total=sum(counts.values())
        for k in STRIDES:
            dist.append(dict(horizon=h,method=m,budget=b,param=p,stride=k,mean_count=counts[k]/len(by),hop_fraction=counts[k]/total,temporal_fraction=counts[k]*k/(h*len(by))))
    old.write_csv(out/'stride_distribution.csv',dist)
    # Additional direct paired comparisons at same nominal calibration budget (not necessarily equal achieved cost).
    direct=[]
    for (h,m,b,p),by in groups.items():
        if m!='rollout_aware': continue
        for ref in ('learned','mixed'):
            other=[v for (hh,mm,bb,pp),v in groups.items() if hh==h and mm==ref and bb==b]
            if len(other)!=1 or set(other[0])!=set(by): raise ValueError('Unmatched baseline')
            dif={}
            for key,rr in by.items():
                delta=np.mean([r['terminal_mse'] for r in other[0][key]])-np.mean([r['terminal_mse'] for r in rr]); dif.setdefault(key[0],[]).append(delta)
            ds=np.array([sum(x) for x in dif.values()]); ns=np.array([len(x) for x in dif.values()]); ix=rng.integers(0,len(ds),size=(5000,len(ds))); bs=ds[ix].sum(1)/ns[ix].sum(1)
            direct.append(dict(horizon=h,budget=b,method=m,reference=ref,reference_minus_method_mse=float(ds.sum()/ns.sum()),ci_low=float(np.quantile(bs,.025)),ci_high=float(np.quantile(bs,.975)),episodes=len(ds)))
    old.write_csv(out/'paired_baselines.csv',direct)
    render(summary,paired,direct,out,dist)


def render(rows,paired,direct,out,dist):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    images=[]; hs=sorted(set(r['horizon'] for r in rows))
    for metric in ('hops','mean_rollout_ms'):
        fig,axes=plt.subplots(1,len(hs),figsize=(5*len(hs),4.5),squeeze=False)
        for ax,h in zip(axes[0],hs):
            group=[r for r in rows if r['horizon']==h]
            for name in sorted(set(r['method'] for r in group)):
                if metric=='mean_rollout_ms' and not (name in ('learned','rollout_aware','mixed') or name.startswith('fixed')): continue
                p=sorted([r for r in group if r['method']==name],key=lambda r:r[metric]); ax.plot([r[metric] for r in p],[r['terminal_mse'] for r in p],marker='o',label=name,alpha=.8)
            ax.set(title=f'H={h}',xlabel=metric,ylabel='Terminal L2 MSE'); ax.grid(alpha=.2); ax.legend(fontsize=6)
        fig.tight_layout(); path=out/f'{metric}.png'; fig.savefig(path,dpi=140); plt.close(fig); images.append(path)
    with (out/'selector_training.csv').open() as f: logs=list(csv.DictReader(f))
    fig,ax=plt.subplots(figsize=(7,4)); ax.plot([int(r['epoch']) for r in logs],[float(r['train_loss']) for r in logs],label='train'); ax.plot([int(r['epoch']) for r in logs],[float(r['validation_loss']) for r in logs],label='validation'); ax.set(xlabel='epoch',ylabel='regret/ranking loss'); ax.legend(); fig.tight_layout(); path=out/'selector_loss.png'; fig.savefig(path,dpi=140); plt.close(fig); images.append(path)
    fig,axes=plt.subplots(1,len(hs),figsize=(5*len(hs),4),squeeze=False)
    for ax,h in zip(axes[0],hs):
        ps=[p for p in paired if p['horizon']==h and p['method'] in ('rollout_aware','learned')]; ps.sort(key=lambda p:(p['method'],p['budget']))
        for i,p in enumerate(ps): ax.plot([p['ci_low'],p['ci_high']],[i,i],color='C0' if p['method']=='rollout_aware' else 'C1'); ax.scatter(p['random_minus_method_mse'],i,color='C0' if p['method']=='rollout_aware' else 'C1')
        ax.axvline(0,color='black',ls='--',lw=1); ax.set_yticks(range(len(ps)),[f"{p['method']} B={p['budget']:g}" for p in ps],fontsize=8); ax.set(title=f'H={h}',xlabel='Random minus learned MSE (positive is better)')
    fig.tight_layout(); path=out/'paired_random.png'; fig.savefig(path,dpi=140); plt.close(fig); images.append(path)
    fig,axes=plt.subplots(1,len(hs),figsize=(5*len(hs),4.5),squeeze=False)
    for ax,h in zip(axes[0],hs):
        dd=[d for d in dist if d['horizon']==h and d['method'] in ('rollout_aware','learned','mixed')]
        keys=sorted(set((d['method'],d['budget']) for d in dd)); bottom=np.zeros(len(keys))
        for k in STRIDES:
            vals=[next(d['hop_fraction'] for d in dd if (d['method'],d['budget'])==key and d['stride']==k) for key in keys]
            ax.bar(range(len(keys)),vals,bottom=bottom,label=f'k={k}'); bottom+=vals
        ax.set_xticks(range(len(keys)),[f'{m}\nB={b:g}' for m,b in keys],rotation=45,ha='right',fontsize=7); ax.set(title=f'H={h}',ylabel='Fraction of selected hops',ylim=(0,1)); ax.legend(fontsize=7)
    fig.tight_layout(); path=out/'stride_distribution.png'; fig.savefig(path,dpi=140); plt.close(fig); images.append(path)
    def table(rs):
        return '<table><tr>'+''.join(f'<th>{html.escape(k)}</th>' for k in rs[0])+'</tr>'+''.join('<tr>'+''.join(f'<td>{html.escape(format(v,".5g") if isinstance(v,float) else str(v))}</td>' for v in r.values())+'</tr>' for r in rs)+'</table>'
    cfg=json.loads((out/'config.json').read_text()) if (out/'config.json').exists() else {}
    (out/'report.html').write_text('<!doctype html><meta charset=utf-8><title>Rollout-aware Adaptive H-JEPA</title><style>body{font:15px system-ui;margin:32px;max-width:1400px}img{max-width:100%}td,th{padding:5px;border:1px solid #ccc}table{border-collapse:collapse}</style><h1>Experiment 3 — Self-supervised rollout-aware stride selection</h1><p>Test status: '+html.escape(str(cfg.get('test_status','synthetic')))+' . Frozen heads; finite continuation targets are approximate, not optimal costs. No future observations in learned inference. Lambda=inf is the fixed longest-stride fallback, not adaptivity. Latency excludes encoders/planning. Paired intervals are exploratory, unadjusted episode bootstrap. Nominal budgets selected on calibration; compare achieved hops and latency.</p>'+''.join('<img src="data:image/png;base64,'+base64.b64encode(p.read_bytes()).decode()+'">' for p in images)+'<h2>Summary</h2>'+table(rows)+'<h2>Matched random</h2>'+table(paired)+'<h2>Same nominal budget comparisons</h2>'+table(direct))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True,help='Experiment 1 seed directory')
    p.add_argument('--local-source',type=Path,required=True,help='Experiment 2 seed directory')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--preflight-only',action='store_true',help='Verify input metadata and test episode eligibility without training or creating output')
    p.add_argument('--checkpoint',type=Path); p.add_argument('--config',type=Path)
    p.add_argument('--val-file',type=Path); p.add_argument('--new-test-file',type=Path)
    p.add_argument('--reuse-old-test',action='store_true',help='Exploratory smoke only; use Experiment 1 cached test episodes')
    p.add_argument('--reuse-exp2-test',action='store_true',help='Exploratory pilot only; re-extract original Experiment 2 official-validation test IDs')
    p.add_argument('--exclude-test-config',type=Path,nargs='*',default=[],help='Other prior evaluation configs on same original validation dataset')
    p.add_argument('--seed',type=int); p.add_argument('--split-seed',type=int,default=2026)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--train-episodes',type=int,default=0); p.add_argument('--selector-val-episodes',type=int,default=50)
    p.add_argument('--cal-episodes',type=int,default=0); p.add_argument('--test-episodes',type=int,default=50)
    p.add_argument('--horizons',type=int,nargs='+',default=[8,16,32]); p.add_argument('--budget-divisors',type=int,nargs='+',default=[2,4,8])
    p.add_argument('--lambdas',type=float,nargs='+',default=[0,.01,.03,.1,.3,1,3]); p.add_argument('--continuation-caps',type=int,nargs='+',default=[2,4,8])
    p.add_argument('--train-windows',type=int,default=1); p.add_argument('--eval-windows',type=int,default=2); p.add_argument('--label-every',type=int,default=2)
    p.add_argument('--collect-batch',type=int,default=64); p.add_argument('--batch-size',type=int,default=256)
    p.add_argument('--epochs',type=int,default=12); p.add_argument('--hidden',type=int,default=64); p.add_argument('--action-dim',type=int,default=8)
    p.add_argument('--lr',type=float,default=.001); p.add_argument('--weight-decay',type=float,default=.01); p.add_argument('--dropout',type=float,default=.1); p.add_argument('--rank-weight',type=float,default=.5)
    p.add_argument('--random-reps',type=int,default=3); p.add_argument('--mix-reps',type=int,default=2); p.add_argument('--encode-batch',type=int,default=64)
    args=p.parse_args()
    if sum(bool(x) for x in (args.reuse_old_test,args.reuse_exp2_test,args.new_test_file))>1 or (args.val_file and (args.reuse_old_test or args.new_test_file)): p.error('Choose one test data mode; --val-file may relocate the original file for --reuse-exp2-test')
    if len(set(args.horizons))!=len(args.horizons) or any(h<8 or h%8 for h in args.horizons): p.error('Horizons must be unique positive multiples of 8')
    if not args.budget_divisors or len(set(args.budget_divisors))!=len(args.budget_divisors) or any(x not in STRIDES for x in args.budget_divisors): p.error('Invalid budgets')
    if not args.continuation_caps or len(set(args.continuation_caps))!=len(args.continuation_caps) or any(x not in STRIDES for x in args.continuation_caps): p.error('Invalid caps')
    if any(not math.isfinite(x) or x<0 for x in args.lambdas): p.error('Lambda grid must be finite and nonnegative')
    args.lambdas=sorted(set(args.lambdas))
    if min(args.train_episodes,args.cal_episodes)<0 or min(args.selector_val_episodes,args.test_episodes,args.train_windows,args.eval_windows,args.label_every,args.collect_batch,args.batch_size,args.epochs,args.hidden,args.action_dim,args.random_reps,args.mix_reps,args.encode_batch)<1: p.error('Invalid sizes')
    if not all(math.isfinite(x) for x in (args.lr,args.weight_decay,args.dropout,args.rank_weight)) or args.lr<=0 or args.weight_decay<0 or not 0<=args.dropout<1 or args.rank_weight<0: p.error('Invalid optimizer settings')
    source=args.source.resolve(); local_source=args.local_source.resolve(); out=args.out.resolve()
    if any(out==s or s in out.parents or out in s.parents for s in (source,local_source)): p.error('Output must be a separate experiment directory')
    if out.exists() and any(out.iterdir()): p.error('Output must be new or empty')
    cfg_record=json.loads((source/'config.json').read_text()); meta=cfg_record['provenance']
    lc=json.loads((local_source/'config.json').read_text())
    if lc['source_provenance']!=meta: raise ValueError('Experiment 2 backbone/cache provenance differs from Experiment 1')
    if args.seed is None: args.seed=int(cfg_record['args']['seed'])
    checkpoint=args.checkpoint or Path(meta['checkpoint'])
    config=args.config or (Path(cfg_record['args']['config']) if cfg_record['args'].get('config') and args.checkpoint is None else checkpoint.parent/'config.yaml')
    if sha256(config)!=meta['config_sha256']: raise ValueError('Original config hash mismatch')
    args.alphas=sorted(set([float(x) for x in lc['args']['alphas']]+[float('inf')]))
    if any(math.isnan(x) or x==float('-inf') for x in args.alphas): raise ValueError('Invalid prior alpha grid')
    device=torch.device(args.device); seed_all(args.seed)
    sys.path.insert(0,str(Path(__file__).resolve().parents[1])); import stable_worldmodel  # native models
    from omegaconf import OmegaConf
    if not OmegaConf.has_resolver('eval'): OmegaConf.register_new_resolver('eval',eval) # trusted config only
    cfg=OmegaConf.load(config)
    cache_file=source/'cache'/'embeddings.pt'
    if sha256(cache_file)!=lc['cache_sha256']: raise ValueError('Experiment 2 cache hash mismatch')
    cached=torch.load(cache_file,map_location='cpu',weights_only=True)
    if cached['meta']!=meta: raise ValueError('Cache metadata mismatch')
    for key in ('train','cal','test'):
        ids=[e['ep'] for e in cached[key]]
        if ids!=meta[key+'_ids'] or len(set(ids))!=len(ids): raise ValueError('Cache episode IDs mismatch')
    if set(meta['cal_ids'])&set(meta['test_ids']): raise ValueError('Original cal/test overlap')
    # Preserve original Experiment 2 selector split for a fair head-to-head comparison.
    byid={e['ep']:e for e in cached['train']}
    train_ids=lc['selector_train_ids']; val_ids=lc['selector_validation_ids']
    if set(train_ids)&set(val_ids) or not set(train_ids+val_ids)<=set(byid): raise ValueError('Invalid prior selector split')
    if args.selector_val_episodes>len(val_ids): raise ValueError('Not enough prior selector validation episodes')
    train=old.limit_eps([byid[i] for i in train_ids],args.train_episodes,args.split_seed+31)
    sel_val=old.limit_eps([byid[i] for i in val_ids],args.selector_val_episodes,args.split_seed+32)
    cal=old.limit_eps(cached['cal'],args.cal_episodes,args.split_seed+12)
    # Exclude both earlier official-val test sets; independent files use separate ID namespaces.
    prior_configs=[lc]+[json.loads(f.read_text()) for f in args.exclude_test_config]
    excluded=set(meta['cal_ids'])|set(meta['test_ids'])
    for rec in prior_configs:
        if rec.get('args',{}).get('new_test_file'):
            if args.new_test_file and args.new_test_file.resolve()==Path(rec.get('test_file',rec['args']['new_test_file'])).resolve():
                raise ValueError('New test file equals previously inspected independent test file')
            if not args.new_test_file and not args.reuse_old_test: raise ValueError('Prior independent test namespace: supply a new independently collected test file or explicitly exploratory mode')
        else:
            if rec['source_provenance']['val_stat'][0]!=meta['val_stat'][0]: raise ValueError('Prior test config has different original validation dataset')
            excluded.update(rec['test_ids'])
    plan_meta=dict(meta,test_ids=sorted(excluded))
    if args.reuse_old_test:
        plan=None
    elif args.reuse_exp2_test:
        if lc['args'].get('new_test_file') or lc['args'].get('reuse_old_test'):
            raise ValueError('--reuse-exp2-test requires prior unused official-validation test IDs')
        import h5py, hdf5plugin
        path=args.val_file or Path(meta['val_file'])
        if path.stat().st_size!=meta['val_stat'][0]: raise ValueError('Original validation file size mismatch')
        if sha256(checkpoint)!=meta['checkpoint_sha256'] or sha256(checkpoint.parent/'normalizer.pt')!=meta['normalizer_sha256']:
            raise ValueError('Original backbone/normalizer hash mismatch')
        with h5py.File(path,'r') as f:
            lengths=f['ep_len'][:]
            ids=[i for i in lc['test_ids'] if lengths[i]>=max(args.horizons)*meta['frameskip']+1]
        if len(ids)<args.test_episodes: raise ValueError(f'Only {len(ids)} prior Experiment 2 test episodes eligible')
        plan=(path,np.array(ids[:args.test_episodes],dtype=int))
    else:
        try: plan=old.fresh_test_plan(args,plan_meta,checkpoint)
        except ValueError as exc:
            if 'unused eligible episodes' in str(exc):
                raise ValueError(str(exc)+' For an explicitly exploratory pilot on the Experiment 2 test split, use --reuse-exp2-test and a separate output directory.') from exc
            raise
    if args.preflight_only:
        print('Preflight passed: training/selector-val/cal episodes:',len(train),len(sel_val),len(cal),flush=True)
        print('Test plan:', 'exploratory cached Experiment 1 episodes' if plan is None else (str(plan[0]),plan[1].tolist()),flush=True)
        return
    models=make_models(cfg,device,args.seed); weight_hashes={}
    for k,m in models.items():
        path=source/'checkpoints'/f'predictor_k{k}.pt'; weight_hashes[str(k)]=sha256(path)
        m.load_state_dict(torch.load(path,map_location=device,weights_only=True),strict=True); m.eval().requires_grad_(False)
    if weight_hashes!=lc['predictor_sha256']: raise ValueError('Predictor hashes differ from Experiment 2')
    dims=lc['selector_dimensions']; local=old.ErrorEstimator(dims['state_dim'],dims['action_dim'],dims['hidden']).to(device)
    local_path=local_source/'selector.pt'
    if sha256(local_path)!=lc['selector_sha256']: raise ValueError('Local selector hash mismatch')
    local.load_state_dict(torch.load(local_path,map_location=device,weights_only=True),strict=True); local.eval().requires_grad_(False)
    probe_path=source/'checkpoints'/'position_probe.pt'; probe=torch.load(probe_path,map_location='cpu',weights_only=True) if probe_path.exists() else None
    thresholds=sorted(set([float(x) for x in json.loads((source/'results'/'thresholds.json').read_text())]+[0.,float('inf')]))
    out.mkdir(parents=True,exist_ok=True)
    def serial(x):
        if isinstance(x,Path): return str(x)
        if isinstance(x,list): return [serial(v) for v in x]
        if isinstance(x,float) and math.isinf(x): return old.param_label(x)
        return x
    record=dict(args={k:serial(v) for k,v in vars(args).items()},source=str(source),local_source=str(local_source),source_provenance=meta,predictor_sha256=weight_hashes,cache_sha256=sha256(cache_file),local_selector_sha256=sha256(local_path),local_config_sha256=sha256(local_source/'config.json'),selector_train_ids=[e['ep'] for e in train],selector_validation_ids=[e['ep'] for e in sel_val],cal_ids=[e['ep'] for e in cal],excluded_official_validation_ids=sorted(excluded),test_status='exploratory previously inspected Experiment 1 test' if args.reuse_old_test else ('exploratory previously inspected Experiment 2 test' if args.reuse_exp2_test else ('independent test file; operator certifies no overlap with prior train/evaluation' if args.new_test_file else 'unused official-validation episodes, excluding Experiments 1 and 2 (not necessarily unseen by backbone)')),config_path=str(config),selector_code_sha256=sha256(Path(__file__)),target='min terminal MSE/error_scale + lambda * hops over fixed-cap continuations; relative regret + weighted ranking')
    if plan is not None:
        record['test_file']=str(plan[0].resolve()); record['planned_test_ids']=plan[1].tolist(); record['test_file_stat']=[plan[0].stat().st_size,plan[0].stat().st_mtime_ns]
    old.write_json(out/'config.json',record)
    train_w=old.windows(train,args.horizons,args.train_windows,args.split_seed+33)
    val_w=old.windows(sel_val,args.horizons,args.train_windows,args.split_seed+34)
    print('Generating self-supervised common-endpoint rollout targets.',flush=True)
    td=collect(models,local,train_w,args,device,args.seed); vd=collect(models,local,val_w,args,device,args.seed+1)
    record['label_counts']=dict(train=len(td),validation=len(vd)); print(record['label_counts'],flush=True)
    selector=train_selector(models,local,td,vd,val_w,args,device,out); del td,vd
    record['selector_dimensions']=dict(state_dim=train[0]['z'].shape[-1],action_dim=train[0]['a'].shape[-1],hidden=args.hidden,action_projection_dim=args.action_dim,max_horizon=max(args.horizons),parameters=sum(p.numel() for p in selector.parameters()))
    record['error_scale']=float(selector.error_scale); record['selector_sha256']=sha256(out/'selector.pt'); old.write_json(out/'config.json',record)
    cw=old.windows(cal,args.horizons,args.eval_windows,args.split_seed+22)
    points=calibrate(models,selector,local,cw,args,device,thresholds,out)
    record['operating_points_sha256']=sha256(out/'operating_points.json')
    if args.reuse_old_test: test=old.limit_eps(cached['test'],args.test_episodes,args.split_seed+35)
    else:
        if [plan[0].stat().st_size,plan[0].stat().st_mtime_ns]!=record['test_file_stat']: raise ValueError('Test file changed after preflight')
        test=old.fresh_test(plan,args,meta,checkpoint,device)
        if not args.new_test_file and not args.reuse_exp2_test and set(e['ep'] for e in test)&excluded: raise ValueError('Prior test overlap')
    record['test_ids']=[e['ep'] for e in test]; old.write_json(out/'config.json',record)
    tw=old.windows(test,args.horizons,args.eval_windows,args.split_seed+(24 if args.reuse_exp2_test else 36))
    evaluate(models,selector,local,tw,points,args,device,probe,out)
    print(f'Report: {out / "report.html"}',flush=True)


if __name__=='__main__': main()
