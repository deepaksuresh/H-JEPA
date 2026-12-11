"""Multi-stride upper level for the 2-level hierarchical planner.

The existing planner (hierarchical_solver.py) plans level 2 with one stride (2 level-1 steps per
hop). Here the upper level has one planner per stride (2, 4, 8), each using the stride predictor
trained in Experiment 1 for that stride, each planning toward the goal with the planner's own cost
(JEPA.criterion) and solver settings over the same lookahead. Then:

  mode=fixed   use one stride (stride.fixed);
  mode=agree   use the longest stride whose plan agrees with the next shorter one: the stride-k
               plan's first landing point is within stride.thresholds[k] (mean squared latent
               distance) of where the stride-k/2 plan is after two hops. Stride 2 always qualifies;
  mode=record  plan every stride, execute stride 2, log the disagreements (threshold calibration).

The chosen plan's first landing point is the subgoal. Level 1 then plans k steps toward it and is
scored on its k-th predicted state only, encoded up to level 2.

Unchanged: cost, solver, replanning interval, end-of-episode horizon schedule, level 1's model.
When the schedule gives the upper level one hop, the original planner's code runs as is.

Enabled by a `stride` section in the eval config (planning_eval.build_solver):
  +stride.mode=agree +stride.heads=DIR +stride.thresholds=FILE.json +stride.log=DIR
  +stride.native=true   builds the "stride 2" planner from the model's own level-2 predictor, so
                        mode=fixed, fixed=2 must reproduce the original planner (code-path check).
"""
import json
import os
import sys
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F

from hierarchical_solver import HierarchicalSolver, LevelCostModel
from stable_worldmodel.solver.solver import planning_call_index

HERE = Path(__file__).resolve().parent
KEY = 100                      # stride-k solver is stored as level_solvers[KEY + k]


class StrideLevel1Cost(LevelCostModel):
    """Level-1 cost for a subgoal `goal_step` level-1 steps ahead (one value per environment):
    encode that predicted state up to level 2 and compare with the subgoal."""

    def get_cost(self, info_dict, action_candidates):
        if 'goal_step' not in info_dict:
            return super().get_cost(info_dict, action_candidates)
        info_dict = self.rollout(info_dict, action_candidates)
        pred = info_dict['predicted_embed_0']                                   # [B, S, T+1, D1]
        step = info_dict['goal_step'].to(pred.device).long().clamp(max=pred.shape[2] - 1)   # [B, S]
        x = pred.gather(2, step[..., None, None].expand(-1, -1, 1, pred.shape[-1]))[:, :, 0]
        b, s = x.shape[:2]
        key = f'embed_{self.level}'
        up = self.upper_models[0].encode({key: x.flatten(0, 1)[:, None]}, key=key,
                                         chunk_temporal_inputs=True, temporal_stride=1)['embed_0']
        up = up.unflatten(0, (b, s))                                            # [B, S, 1, D2]
        goal = info_dict['goal_embed_0'].to(up.device).expand_as(up).detach()
        return F.mse_loss(up, goal, reduction='none').sum(dim=(2, 3))


@torch.no_grad()
def action_queue(level1, action_encoder, k, h5_path, normalizer, frameskip, n=4000, seed=0):
    """Typical compressed actions for a stride-k predictor: recorded windows of k level-1 actions
    passed through that predictor's own action encoder (as JEPA.encode fills the model's own queue)."""
    import h5py, hdf5plugin  # noqa: F401,E401
    dev = next(action_encoder.parameters()).device
    mean = torch.as_tensor(normalizer['stats']['action']['mean']).float().reshape(1, -1)
    std = torch.as_tensor(normalizer['stats']['action']['std']).float().reshape(1, -1)
    rng = np.random.default_rng(seed); wins = []
    with h5py.File(h5_path, 'r') as f:
        lengths, offsets = f['ep_len'][:], f['ep_offset'][:]
        for ep in rng.permutation(len(lengths)):
            t = (int(lengths[ep]) - 1) // frameskip + 1
            if t - 1 < k:
                continue
            off = int(offsets[ep])
            raw = torch.from_numpy(f['action'][off:off + (t - 1) * frameskip]).float()
            raw = torch.nan_to_num((raw - mean) / std, nan=0., posinf=0., neginf=0.).reshape(t - 1, -1).to(dev)
            a = level1.action_embed(raw[None])[0]                                # [t-1, A]
            for st in rng.choice(t - k, min(40, t - k), replace=False):
                wins.append(a[st:st + k])
            if len(wins) >= n:
                break
    w = torch.stack(wins[:n])                                                    # [n, k, A]
    return action_encoder(w[:, None])[:, 0].float()                              # [n, latent action dim]


def build_stride_levels(cfg, model, strides, device):
    """One JEPA level per stride: the backbone's level-2 encoder with the Experiment 1 predictor,
    action encoder and action embedding for that stride, plus its action queue."""
    from omegaconf import OmegaConf
    # Experiment 1's run.py/core.py: copied next to this file (its README's install step) or at the repo root
    for d in (HERE, HERE.parents[1] / 'adaptive_stride'):
        if (d / 'run.py').exists() and str(d) not in sys.path:
            sys.path.insert(0, str(d))
    from run import make_models                                                  # Experiment 1's own builder
    from models.jepa import JEPA
    st = cfg.stride
    ckpt_dir = Path(str(cfg.policy)).parent
    if not OmegaConf.has_resolver('eval'):
        OmegaConf.register_new_resolver('eval', eval)                            # trusted local config only
    train_cfg = OmegaConf.load(st.get('config') or ckpt_dir / 'config.yaml')
    normalizer = torch.load(ckpt_dir / 'normalizer.pt', map_location='cpu', weights_only=False)
    h5 = Path(st.get('train_h5') or Path(str(cfg.cache_dir)) / 'fourroom_tp35_d1.h5')
    frameskip = int(train_cfg.data.dataset.level1.frameskip)
    heads = make_models(train_cfg, device, int(st.get('head_seed', cfg.seed)))
    l1, l2 = model.get_level(1), model.get_level(2)
    levels = {}
    for k in strides:
        sp = heads[k]
        sp.load_state_dict(torch.load(Path(st.heads) / f'predictor_k{k}.pt', map_location=device, weights_only=True), strict=True)
        jepa = JEPA(encoder=l2.encoder, predictor=sp.predictor, action_embed=sp.action_embed, action_encoder=sp.action_encoder,
                    level=2, action_queue_size=4000, temporal_stride=k, temporal_window_size=1, target_length=2)
        jepa = jepa.to(device).eval().requires_grad_(False)
        jepa.latent_action_queue = action_queue(l1, jepa.action_encoder, k, h5, normalizer, frameskip)
        jepa.planning_context = 1
        q = jepa.latent_action_queue
        print(f'[stride] k={k}: predictor loaded, action queue {tuple(q.shape)} mean {q.mean(0).tolist()} std {q.std(0).tolist()}', flush=True)
        levels[k] = jepa
    return levels


def build_multi_stride_solver(cfg, model):
    assert model.num_levels == 2, 'multi-stride planning is written for 2-level models'
    st = cfg.stride
    level_models = [model.get_level(1), model.get_level(2)]
    device = next(model.parameters()).device
    strides = [int(k) for k in st.get('strides', [2, 4, 8])]
    mode = str(st.mode)
    if st.get('native', False):
        assert mode == 'fixed' and int(st.fixed) == 2, 'native check runs fixed stride 2 only'
        levels = {2: level_models[1]}
    else:
        need = strides if mode in ('agree', 'record') else sorted({2, int(st.fixed)})
        levels = build_stride_levels(cfg, model, need, device)
    solvers = {
        1: hydra.utils.instantiate(cfg.solver.solvers.level1, model=StrideLevel1Cost(model=level_models[0], upper_models=level_models[1:])),
        2: hydra.utils.instantiate(cfg.solver.solvers.level2, model=LevelCostModel(model=level_models[1], upper_models=[])),
    }
    for k, jepa in levels.items():
        solvers[KEY + k] = hydra.utils.instantiate(cfg.solver.solvers.level2, model=LevelCostModel(model=jepa, upper_models=[]))
    thresholds = {}
    if mode == 'agree':
        raw = json.loads(Path(st.thresholds).read_text()) if isinstance(st.thresholds, str) else dict(st.thresholds)
        thresholds = {int(k): float(v) for k, v in raw.items()}
        assert all(k in thresholds for k in strides if k > 2), f'thresholds missing for some of {strides}'
    return MultiStrideSolver(solvers, level_models, strides=sorted(levels), mode=mode, fixed=int(st.get('fixed', 2)),
                             thresholds=thresholds, log_dir=st.get('log'))


class MultiStrideSolver(HierarchicalSolver):
    def __init__(self, level_solvers, level_models, *, strides, mode, fixed, thresholds, log_dir=None):
        super().__init__(level_solvers=level_solvers, level_models=level_models)
        assert mode in ('fixed', 'agree', 'record')
        self.strides, self.mode, self.fixed, self.thresholds = list(strides), mode, int(fixed), dict(thresholds)
        self.base_stride = int(level_models[1].temporal_stride)
        self.log_path = None
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            self.log_path = Path(log_dir) / f'stride_log_{os.getpid()}.jsonl'

    def configure(self, *, action_space, n_envs, config):
        self._n_envs, self._config = n_envs, config
        self._action_dim = int(np.prod(action_space.shape[1:]))
        for key, solver in self.level_solvers.items():
            level = 1 if key == 1 else 2
            solver.configure(action_space=action_space, n_envs=n_envs, config=self._level_plan_config(level), level=level)

    def _log(self, **row):
        if self.log_path is not None:
            with open(self.log_path, 'a') as f:
                f.write(json.dumps(row) + '\n')

    @staticmethod
    def _where(info_dict):
        """Agent position and closed door at this planning call (logging only: where each stride was chosen)."""
        out = {}
        for key in ('xy', 'goal_state', 'closed_door_idx'):
            v = info_dict.get(key)
            if v is not None:
                try:
                    out[key] = np.asarray(v.detach().cpu() if torch.is_tensor(v) else v, dtype=float).reshape(len(v), -1)[:, -2:].tolist()
                except Exception:
                    pass
        return out

    @staticmethod
    def choose(plans, strides, mode, fixed, thresholds, n):
        """Stride per environment and the disagreement of each long plan with the next shorter one.
        plans[k]: [n, hops_k + 1, D] predicted level-2 states (index 0 = current state)."""
        dis = {}
        for k in strides:
            h = k // 2
            if k > min(strides) and h in plans and plans[h].shape[1] > 2:
                dis[k] = (plans[k][:, 1].float() - plans[h][:, 2].float()).square().mean(-1)
        low = min(plans)
        chosen = torch.full((n,), low, dtype=torch.long)
        if mode == 'fixed':
            chosen[:] = max(k for k in plans if k <= fixed) if any(k <= fixed for k in plans) else low
        elif mode == 'agree':
            for k in sorted(dis):                                    # ascending: the longest agreeing stride wins
                chosen = torch.where(dis[k] <= thresholds[k], torch.full_like(chosen, k), chosen)
        return chosen, dis

    def solve(self, info_dict, steps_taken, eval_budget):
        schedules = self._horizon_schedules(eval_budget=eval_budget)
        call = planning_call_index(replanning_interval=self._replanning_interval(), steps_taken=steps_taken)
        h2 = int(schedules[2][call])
        if h2 == 1:                                                  # one upper hop left: the original planner's path
            self._log(call=call, steps_taken=steps_taken, upper_skipped=True)
            return super().solve(info_dict, steps_taken, eval_budget)

        lookahead = h2 * self.base_stride                            # level-1 steps the upper level looks ahead
        obs = self._encode_all_levels(info_dict=info_dict, key='pixels')
        goal = self._encode_all_levels(info_dict=info_dict, key='goal')
        cfg1, cfg2 = self._level_plan_config(1), self._level_plan_config(2)
        active = [k for k in self.strides if k <= lookahead] or [min(self.strides)]
        if self.mode == 'fixed':
            active = [max([k for k in active if k <= self.fixed] or [min(active)])]

        plans, hops = {}, {}
        for k in active:
            info = dict(info_dict)
            info['embed_0'] = obs['embed_2']
            info['action_cost_weight'] = cfg2.action_cost_weight
            info['goal_embed_0'] = goal['embed_2']
            info['goal_embed_0_level'] = 2
            info['goal_embed_0_in_upper_space'] = False
            hops[k] = -(-lookahead // k)
            res = self.level_solvers[KEY + k].solve(info_dict=info, planning_horizon=hops[k], steps_taken=steps_taken, eval_budget=eval_budget)
            plans[k] = res['predictions']['predicted_embed_0']       # [n, hops + 1, D], cpu

        n = self.n_envs
        chosen, dis = self.choose(plans, active, self.mode, self.fixed, self.thresholds, n)
        device = goal['embed_2'].device
        sub = torch.stack([plans[int(k)][i, 1] for i, k in enumerate(chosen.tolist())]).to(device)[:, None]   # [n, 1, D]
        last = torch.tensor([hops[int(k)] == 1 for k in chosen.tolist()], device=device)
        if last.any():                                               # the plan's only prediction should be the goal itself
            sub[last] = goal['embed_2'][last].to(sub.dtype)
        self._log(call=call, steps_taken=steps_taken, lookahead=lookahead, hops={str(k): v for k, v in hops.items()},
                  chosen=chosen.tolist(), disagreement={str(k): v.tolist() for k, v in dis.items()}, **self._where(info_dict))

        info1 = dict(info_dict)
        info1['embed_0'] = obs['embed_1']
        info1['action_cost_weight'] = cfg1.action_cost_weight
        info1['goal_embed_0'] = sub
        info1['goal_embed_0_in_upper_space'] = True
        info1['goal_step'] = chosen.to(device)
        res1 = self.level_solvers[1].solve(info_dict=info1, planning_horizon=int(chosen.max()), steps_taken=steps_taken, eval_budget=eval_budget)
        return {'actions': res1['actions']}
