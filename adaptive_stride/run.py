"""Offline FourRoom oracle experiment on one upper level of an N-level model. Run from h_jepa/.
No original H-JEPA files are modified. Only load trusted checkpoints/configs.

--level L (default 2) trains the stride predictors on level L. Units: one level-L "step" is one
level-(L-1) step, i.e. C = prod(stride of levels 2..L-1) level-1 steps (C = 1 for level 2). States are
the level-L latents at every level-1 step; the action input of a stride-k predictor is the k
level-(L-1) action embeddings covering the next k*C level-1 steps, exactly what the trained model feeds
level L. With L = 2 this is the original experiment.
"""
import argparse, csv, hashlib, json, os, random, subprocess, sys, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from core import STRIDES, mse, rollout


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def save_csv(path, rows):
    if not rows: return
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def sha256(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def atomic_save(obj, path):
    tmp = path.with_suffix('.tmp'); torch.save(obj,tmp); tmp.replace(path)


def read_cache(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def select_episodes(lengths, limit, seed, min_length):
    ids = np.flatnonzero(lengths >= min_length)
    ids = np.random.default_rng(seed).permutation(ids)
    return ids[:limit] if limit else ids


def level_cover(model, level):
    """Level-1 steps covered by one level-(level-1) step (C in the module docstring)."""
    c = 1
    for n in range(2, level):
        c *= int(model.get_level(n).temporal_stride)
    return c


@torch.no_grad()
def action_tokens(model, level, a1):
    """Action input of level `level` at every level-1 start time.

    a1: [T, A1] level-1 action embeddings (one per level-1 step). Returns [T', A] where token t covers the
    level_cover(model, level) level-1 steps starting at t. For level 2 this is a1 itself; above, each
    level's frozen action encoder + action embedding pools the previous level's tokens, as JEPA.encode does
    (full windows only, no padding).
    """
    tok, cover = a1, 1
    for n in range(2, level):
        lv = model.get_level(n); s = int(lv.temporal_stride)
        m = len(tok) - (s - 1) * cover
        if m <= 0:
            raise ValueError(f'Episode too short for level-{level} action tokens')
        win = torch.stack([tok[j * cover:j * cover + m] for j in range(s)], 1)          # [m, s, A]
        tok = lv.action_embed(lv.action_encoder(win[None]))[0].float()                    # [m, A']
        cover *= s
    return tok


@torch.no_grad()
def extract(path, ids, model, normalizer, device, frameskip, encode_batch, level=2):
    """Use repository HDF5 layout and normalization order. Cache all L1-grid states.
    Only window_size=1 is supported; no temporal chunking or random crops.
    """
    import h5py, hdf5plugin  # registers HDF5 compression filters
    l1 = model.get_level(1)
    mean = torch.as_tensor(normalizer['stats']['action']['mean']).float().reshape(1,-1)
    std = torch.as_tensor(normalizer['stats']['action']['std']).float().reshape(1,-1)
    rgb_mean = torch.tensor([.485,.456,.406], device=device).view(1,3,1,1)
    rgb_std = torch.tensor([.229,.224,.225], device=device).view(1,3,1,1)
    result=[]
    with h5py.File(path,'r') as f:
        lengths, offsets=f['ep_len'][:], f['ep_offset'][:]
        for i, ep in enumerate(ids):
            n, off = int(lengths[ep]), int(offsets[ep]); t=(n-1)//frameskip+1
            # No action after the last observation is consumed.
            raw=torch.from_numpy(f['action'][off:off+(t-1)*frameskip]).float()
            if not torch.isfinite(raw).all(): raise ValueError(f'Nonfinite action inside episode {ep}')
            raw=torch.nan_to_num((raw-mean)/std,nan=0.,posinf=0.,neginf=0.)
            raw=raw.reshape(t-1,-1).to(device)
            a=action_tokens(model, level, l1.action_embed(raw[None])[0].float()).cpu()
            zs=[]
            for start in range(0,t,encode_batch):
                stop=min(start+encode_batch,t)
                x=torch.from_numpy(f['pixels'][off+start*frameskip:off+stop*frameskip:frameskip])
                if x.shape[-1]==3: x=x.permute(0,3,1,2)
                if x.dtype!=torch.uint8 or x.shape[1]!=3: raise ValueError(f'Unexpected image shape/dtype {x.shape} {x.dtype}')
                x=(x.to(device).float()/255-rgb_mean)/rgb_std
                cur=l1.encode({'pixels':x[None]})['embed_0']
                for n in range(2, level+1):   # window size 1: each level encodes point by point
                    cur=model.get_level(n).encode({'pixels':cur},chunk_temporal_inputs=False)['embed_0']
                zs.append(cur[0].float().cpu())
            z=torch.cat(zs)
            xy=torch.from_numpy(f['xy'][off:off+(t-1)*frameskip+1:frameskip]).float() if 'xy' in f else None
            if not torch.isfinite(z).all() or not torch.isfinite(a).all(): raise ValueError('Nonfinite cached embeddings')
            cover=level_cover(model, level)
            assert len(z)==t and len(a)==t-cover
            result.append(dict(ep=int(ep),z=z,a=a,xy=xy,cover=cover))
            if (i+1)%100==0 or i==len(ids)-1: print(f'{path.name}: encoded {i+1}/{len(ids)} episodes',flush=True)
    return result


class StridePredictor(nn.Module):
    def __init__(self, level):
        super().__init__(); self.action_encoder=level.action_encoder; self.action_embed=level.action_embed; self.predictor=level.predictor
    def forward(self,z,a):
        act=self.action_embed(self.action_encoder(a[:,None]))
        return self.predictor(z[:,None],act)[:,0]


def make_models(cfg,device,seed,level=2):
    from hjepa_utils import create_world_model
    from omegaconf import OmegaConf
    models={}
    for k in STRIDES:
        seed_all(seed) # same initialization for identical-shaped components
        c=OmegaConf.create(OmegaConf.to_container(cfg,resolve=True))
        lc=c[f'level{level}']; dc=c.data.dataset[f'level{level}']
        lc.stride=k; lc.wm.history_size=1; lc.wm.rollout_n=1
        dc.frameskip=k; dc.num_steps=2
        # Same positional capacity across all action encoders for matched parameter counts.
        lc.action_encoder.max_chunk=max(STRIDES)+1
        lc.action_encoder.queue_size=0
        wm,_=create_world_model(c)
        models[k]=StridePredictor(wm.get_level(level)).to(device)
        del wm
    return models


def pairs(episodes,k):
    # All four models use exactly the same start points, valid for longest stride.
    z,a,y=[],[],[]
    for ep in episodes:
        c=ep.get('cover',1); n=len(ep['z'])-max(STRIDES)*c
        if n<=0: continue
        z.append(ep['z'][:n]); y.append(ep['z'][k*c:k*c+n]); a.append(torch.stack([ep['a'][t:t+k*c:c] for t in range(n)]))
    if not z: raise ValueError('No valid training transitions')
    return TensorDataset(torch.cat(z),torch.cat(a),torch.cat(y))


def train_models(models,train,cal,args,out,device):
    logs=[]
    for k,model in models.items():
        seed_all(args.seed)
        ds=pairs(train,k); vs=pairs(cal,k)
        dl=DataLoader(ds,batch_size=args.batch_size,shuffle=True,drop_last=True,generator=torch.Generator().manual_seed(args.seed))
        if len(dl)==0: raise ValueError('Increase training data or decrease batch size')
        vl=DataLoader(vs,batch_size=args.batch_size,shuffle=False)
        opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=.001)
        best=float('inf')
        for epoch in range(args.epochs):
            model.train(); losses=[]
            for z,a,y in dl:
                opt.zero_grad(set_to_none=True); loss=mse(model(z.to(device),a.to(device)),y.to(device)).mean()
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step(); losses.append(float(loss.detach()))
            model.eval(); vals=[]
            with torch.no_grad():
                for z,a,y in vl: vals.extend(mse(model(z.to(device),a.to(device)),y.to(device)).cpu().tolist())
            val=float(np.mean(vals)); row=dict(stride=k,epoch=epoch+1,train_mse=float(np.mean(losses)),cal_mse=val); logs.append(row); print(row,flush=True)
            if val<best: best=val; atomic_save(model.state_dict(),out/'checkpoints'/f'predictor_k{k}.pt')
        model.load_state_dict(torch.load(out/'checkpoints'/f'predictor_k{k}.pt',map_location=device,weights_only=True)); model.eval()
    save_csv(out/'results'/'training.csv',logs)


@torch.no_grad()
def local_errors(models,episodes,device):
    rows=[]
    for ep in episodes:
        z,a=ep['z'].to(device),ep['a'].to(device); c=ep.get('cover',1); n=len(z)-max(STRIDES)*c
        for k in STRIDES:
            for start in range(0,n,512):
                idx=list(range(start,min(start+512,n)))
                pred=models[k](z[idx],torch.stack([a[t:t+k*c:c] for t in idx]))
                for t,e in zip(idx,mse(pred,z[[t+k*c for t in idx]]).cpu().tolist()): rows.append(dict(episode=ep['ep'],t=t,k=k,error=e))
    return rows


def fit_probe(train):
    if any(ep['xy'] is None for ep in train): return None
    z=torch.cat([ep['z'] for ep in train]).double(); xy=torch.cat([ep['xy'] for ep in train]).double().reshape(len(z),-1)
    if xy.shape[1]!=2 or not torch.isfinite(xy).all(): return None
    x=torch.cat([z,torch.ones(len(z),1,dtype=z.dtype)],1); reg=torch.eye(x.shape[1],dtype=x.dtype)*.01; reg[-1,-1]=0
    return torch.linalg.solve(x.T@x+reg,x.T@xy).float()


def benchmark(models,device,d,a_dim,repeats=30):
    """Synchronized single-call latency; includes action encoder + predictor."""
    z=torch.zeros(1,d,device=device); costs={}
    sync=lambda: torch.cuda.synchronize(device) if device.type=='cuda' else None
    with torch.no_grad():
        for k in STRIDES:
            a=torch.zeros(1,k,a_dim,device=device)
            for _ in range(5): models[k](z,a)
            sync(); times=[]
            for _ in range(repeats):
                t=time.perf_counter(); models[k](z,a); sync(); times.append((time.perf_counter()-t)*1000)
            costs[k]=float(np.median(times))
    return costs


def evaluate(models,test,thresholds,horizons,args,out,device,costs,probe):
    rng=np.random.default_rng(args.split_seed+123); metrics=[]; decisions=[]; windows=[]
    for h in horizons:
        for ep in test:
            n=len(ep['z'])-h*ep.get('cover',1)
            if n<=0: continue
            starts=rng.choice(n,min(n,args.windows_per_episode),replace=False)
            for st in sorted(starts): windows.append((h,ep,int(st)))
        if not any(w[0]==h for w in windows): raise ValueError(f'No test windows for horizon {h}')
    for wi,(h,ep,st) in enumerate(windows):
        c=ep.get('cover',1)   # the window is handed to rollout() in level-L steps: every c-th state and action token
        z=ep['z'][st:st+h*c+1:c].to(device); a=ep['a'][st:st+h*c:c].to(device); xy=ep['xy']; ep_id=ep['ep']
        def timed_rollout(**kw):
            if device.type=="cuda": torch.cuda.synchronize(device)
            start_time=time.perf_counter(); final,rows=rollout(z,a,models,h,**kw)
            if device.type=="cuda": torch.cuda.synchronize(device)
            return final,rows,(time.perf_counter()-start_time)*1000
        def record(method,eps,rep,final,rows,elapsed):
            pos=float('nan')
            if probe is not None and xy is not None:
                p=torch.cat([final.cpu(),torch.ones(1)])@probe; pos=float(torch.linalg.vector_norm(p-xy[st+h*c].reshape(-1)))
            metrics.append(dict(episode=ep_id,start=st,horizon=h,method=method,epsilon=eps,rep=rep,terminal_mse=float(mse(final,z[-1])),position_error=pos,calls=len(rows),actual_calls=sum(r['oracle_calls'] for r in rows),actual_eval_ms=elapsed,selected_ms=sum(costs[r['k']] for r in rows),candidate_ms=sum(sum(costs[k] for k in r['candidate_errors']) for r in rows),mean_stride=h/len(rows),violations=sum(r['violation'] for r in rows)))
            if method=='oracle':
                for r in rows:
                    x,y=(float('nan'),float('nan')) if xy is None else map(float,xy[st+r['t']*c].reshape(-1)[:2]); decisions.append(dict(episode=ep_id,start=st,horizon=h,epsilon=eps,t=st+r['t']*c,k=r['k'],error=r['error'],violation=int(r['violation']),x=x,y=y))
        for k in STRIDES:
            final,rows,elapsed=timed_rollout(schedule=[k]*(h//k)); record(f'fixed{k}',None,0,final,rows,elapsed)
        for eps in thresholds:
            final,rows,elapsed=timed_rollout(epsilon=eps); record('oracle',eps,0,final,rows,elapsed)
            schedule=[r['k'] for r in rows]
            for rep in range(args.random_reps):
                final,rs,elapsed=timed_rollout(schedule=rng.permutation(schedule).tolist()); record('random',eps,rep,final,rs,elapsed)
        if (wi+1)%100==0: print(f'Rollouts {wi+1}/{len(windows)}',flush=True)
    save_csv(out/'results'/'rollout_metrics.csv',metrics); save_csv(out/'results'/'selected_strides.csv',decisions)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True,type=Path); p.add_argument('--home',type=Path,default=os.environ.get('HJEPA_HOME')); p.add_argument('--out',required=True,type=Path); p.add_argument('--config',type=Path); p.add_argument('--seed',type=int,default=42); p.add_argument('--split-seed',type=int,default=2026); p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--train-episodes',type=int,default=1000); p.add_argument('--val-episodes',type=int,default=100); p.add_argument('--epochs',type=int,default=7); p.add_argument('--batch-size',type=int,default=128); p.add_argument('--lr',type=float,default=5e-5); p.add_argument('--encode-batch',type=int,default=64); p.add_argument('--horizons',type=int,nargs='+',default=[8,16,32]); p.add_argument('--windows-per-episode',type=int,default=2); p.add_argument('--random-reps',type=int,default=3); p.add_argument('--threshold-count',type=int,default=9); p.add_argument('--reuse-cache',action='store_true'); p.add_argument('--level',type=int,default=2,help='upper level to train the stride predictors on'); p.add_argument('--train-file',type=Path,help='default: HOME/fourroom_tp35_d1.h5'); p.add_argument('--val-file',type=Path,help='default: HOME/fourroom_tp35_d1_val.h5'); args=p.parse_args()
    if args.train_episodes<0: p.error('train-episodes must be nonnegative; 0 means all eligible')
    if args.home is None: p.error('--home or HJEPA_HOME required')
    if any(h<8 or h%8 for h in args.horizons): p.error('horizons must be positive multiples of 8')
    if min(args.epochs,args.batch_size,args.encode_batch,args.val_episodes,args.windows_per_episode,args.random_reps,args.threshold_count)<1 or args.batch_size<2 or args.val_episodes<4: p.error('invalid training/evaluation sizes')
    # Native checkpoint classes use imports relative to h_jepa/.
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    import stable_worldmodel  # noqa
    from omegaconf import OmegaConf
    if not OmegaConf.has_resolver('eval'): OmegaConf.register_new_resolver('eval',eval) # trusted local config only
    cfg_path=args.config or args.checkpoint.parent/'config.yaml'; cfg=OmegaConf.load(cfg_path)
    L=args.level
    if not 2<=L<=int(cfg.num_levels): raise ValueError(f'--level must be in [2, {int(cfg.num_levels)}]')
    if any(int(cfg[f'level{n}'].window_size)!=1 for n in range(2,L+1)) or any(cfg[f'level{n}'].wm.use_proprio for n in range(1,L+1)): raise ValueError('Requires a pixel-only checkpoint with window_size=1 at every level up to --level')
    frameskip=int(cfg.data.dataset.level1.frameskip)
    if frameskip!=5: raise ValueError('Expected FourRoom L1 frameskip=5')
    device=torch.device(args.device); seed_all(args.seed); out=args.out
    for d in ('checkpoints','results','figures','cache'): (out/d).mkdir(parents=True,exist_ok=True)
    normalizer_path=args.checkpoint.parent/'normalizer.pt'
    train_path=args.train_file or args.home/'fourroom_tp35_d1.h5'; val_path=args.val_file or args.home/'fourroom_tp35_d1_val.h5'
    import h5py,hdf5plugin
    cover=1
    for n in range(2,L): cover*=int(cfg[f'level{n}'].stride)
    with h5py.File(train_path,'r') as f: train_ids=select_episodes(f['ep_len'][:],args.train_episodes,args.split_seed,8*cover*frameskip+1)
    # Keep short episodes in training; require only the smallest evaluation horizon in validation.
    with h5py.File(val_path,'r') as f: val_ids=select_episodes(f['ep_len'][:],args.val_episodes,args.split_seed+1,min(args.horizons)*cover*frameskip+1)
    if len(val_ids)<4: raise ValueError('Not enough validation episodes')
    # Split by episode, not by overlapping windows; fixed before looking at errors.
    cut=len(val_ids)//2; cal_ids,test_ids=val_ids[:cut],val_ids[cut:]
    meta=dict(checkpoint=str(args.checkpoint.resolve()),checkpoint_sha256=sha256(args.checkpoint),normalizer_sha256=sha256(normalizer_path),config_sha256=sha256(cfg_path),train_file=str(train_path.resolve()),val_file=str(val_path.resolve()),train_stat=[train_path.stat().st_size,train_path.stat().st_mtime_ns],val_stat=[val_path.stat().st_size,val_path.stat().st_mtime_ns],train_ids=train_ids.tolist(),cal_ids=cal_ids.tolist(),test_ids=test_ids.tolist(),frameskip=frameskip)
    if L!=2: meta['level']=L   # level 2 keeps the original provenance, so existing caches stay valid
    try: commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
    except Exception: commit='unknown'
    meta['commit']=commit
    cache_path=out/'cache'/'embeddings.pt'
    if args.reuse_cache and cache_path.exists():
        cached=read_cache(cache_path)
        if cached['meta']!=meta: raise ValueError('Cache provenance mismatch; remove cache or use new output directory')
        train,cal,test=(cached[k] for k in ('train','cal','test'))
    else:
        wm=torch.load(args.checkpoint,map_location=device,weights_only=False).eval().requires_grad_(False)
        normalizer=torch.load(normalizer_path,map_location='cpu',weights_only=False)
        train=extract(train_path,train_ids,wm,normalizer,device,frameskip,args.encode_batch,L)
        cal=extract(val_path,cal_ids,wm,normalizer,device,frameskip,args.encode_batch,L)
        test=extract(val_path,test_ids,wm,normalizer,device,frameskip,args.encode_batch,L)
        del wm
        atomic_save(dict(meta=meta,train=train,cal=cal,test=test),cache_path)
    (out/'config.json').write_text(json.dumps(dict(args=vars(args),provenance=meta),default=str,indent=2))
    models=make_models(cfg,device,args.seed,L); train_models(models,train,cal,args,out,device)
    c=local_errors(models,cal,device); t=local_errors(models,test,device)
    save_csv(out/'results'/'calibration_errors.csv',c); save_csv(out/'results'/'per_transition_errors.csv',t)
    # Quantiles of calibration errors ONLY; same absolute threshold across strides.
    thresholds=sorted(set([0.0]+np.quantile([r['error'] for r in c],np.linspace(.05,.99,args.threshold_count)).tolist()+[float('inf')]))
    (out/'results'/'thresholds.json').write_text(json.dumps([x if np.isfinite(x) else 'inf' for x in thresholds],indent=2))
    probe=fit_probe(train)
    if probe is not None: atomic_save(probe,out/'checkpoints'/'position_probe.pt')
    costs=benchmark(models,device,train[0]['z'].shape[-1],train[0]['a'].shape[-1]); (out/'results'/'latency_ms.json').write_text(json.dumps(costs,indent=2))
    evaluate(models,test,thresholds,args.horizons,args,out,device,costs,probe)
    from report import render
    render(out)
    print(f'Report: {out / "report.html"}',flush=True)

if __name__=='__main__': main()
