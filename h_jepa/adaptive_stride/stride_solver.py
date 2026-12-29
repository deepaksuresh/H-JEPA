"""Multi-stride upper levels for the hierarchical planner (any number of levels).

The existing planner (hierarchical_solver.py) plans every upper level with one stride (2 steps of the
level below per hop). Here an upper level can have one planner per stride (2, 4, 8), each using the
stride predictor trained for that level and stride by Experiment 1 (adaptive_stride/run.py --level L) or
with the model itself (the checkpoint's own stride heads, level.stride_heads in the training config),
each planning with the planner's own cost (JEPA.criterion) and solver settings. Top-down, at each level:

  1. every stride that fits plans toward the target: the goal at the top level, the subgoal handed
     down by the level above at the others (scored after encoding this level's final state one level up);
  2. one stride is chosen (stride.mode):
       fixed   the largest stride <= stride.fixed that fits;
       agree   the longest stride whose first landing point is within stride.thresholds[level][k] (mean
               squared latent distance) of where the half-stride plan is after two hops; a stride whose
               half is not among the level's strides (3 with strides 2 and 3) is compared with where the
               level below gets to by planning to the shortest stride's first subgoal and on toward its
               second; the shortest stride always qualifies;
       record  the shortest stride is executed and every stride's disagreement is logged (thresholds);
  3. the chosen plan's first landing point becomes the target of the level below, which must reach it
     in (stride x that level's step) level-1 steps.
Level 1 plans that many steps and is scored on that predicted state only, encoded up to level 2.

A level without stride predictors uses the model's own predictor at its trained stride.
Unchanged: cost, solver, replanning interval, end-of-episode horizon schedule, level 1's model. When the
schedule leaves the top level one hop, the original planner's code runs as is.

Enabled by a `stride` section in the eval config (planning_eval.build_solver):
  +stride.mode=agree +stride.heads.level2=DIR [+stride.heads.level3=DIR ...]
  +stride.heads.level2=model   the checkpoint's own stride heads instead of an Experiment 1 directory
  +stride.thresholds=FILE.json +stride.log=DIR
  +stride.native=true   no stride predictors at all: every level uses the model's own predictor
                        (a check of this code path against the original planner).
  +stride.parallel=false   plan a level's strides one after another instead of concurrently (same results).
  +stride.lazy=false       agree mode: plan every stride at every call, instead of a shorter one only when needed.
"""
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F

from hierarchical_solver import HierarchicalSolver, LevelCostModel
from stable_worldmodel.solver.solver import planning_call_index

HERE = Path(__file__).resolve().parent
KEY = 100                      # the stride-k solver of level L is stored as level_solvers[KEY * L + k]


def _experiment1():
    """Experiment 1's run.py/core.py: copied next to this file (its README's install step) or at the repo root."""
    for d in (HERE.parents[1] / 'adaptive_stride', HERE):            # inserted last = searched first: a copy next to this file wins
        if (d / 'run.py').exists():
            if str(d) in sys.path:
                sys.path.remove(str(d))
            sys.path.insert(0, str(d))
    import run
    return run


class StrideCost(LevelCostModel):
    """Cost of a level below the top for a target `goal_step` of its own steps ahead (one value per
    environment): encode that predicted state one level up and compare with the target there."""

    def get_cost(self, info_dict, action_candidates):
        if 'goal_step' not in info_dict:
            return super().get_cost(info_dict, action_candidates)
        info_dict = self.rollout(info_dict, action_candidates)
        pred = info_dict['predicted_embed_0']                                   # [B, S, T+1, D]
        step = info_dict['goal_step'].to(pred.device).long().clamp(max=pred.shape[2] - 1)   # [B, S]
        x = pred.gather(2, step[..., None, None].expand(-1, -1, 1, pred.shape[-1]))[:, :, 0]
        b, s = x.shape[:2]
        key = f'embed_{self.level}'
        up = self.upper_models[0].encode({key: x.flatten(0, 1)[:, None]}, key=key,
                                         chunk_temporal_inputs=True, temporal_stride=1)['embed_0']
        up = up.unflatten(0, (b, s))                                            # [B, S, 1, D_up]
        goal = info_dict['goal_embed_0'].to(up.device).expand_as(up).detach()
        return F.mse_loss(up, goal, reduction='none').sum(dim=(2, 3))


@torch.no_grad()
def action_queue(model, level, action_encoder, k, h5_path, normalizer, frameskip, n=4000, seed=0):
    """Typical compressed actions of a stride-k predictor at `level`: recorded windows of k level-(level-1)
    actions passed through that predictor's own action encoder (as JEPA.encode fills the model's own queue)."""
    import h5py, hdf5plugin  # noqa: F401,E401
    run = _experiment1()
    dev = next(action_encoder.parameters()).device
    mean = torch.as_tensor(normalizer['stats']['action']['mean']).float().reshape(1, -1)
    std = torch.as_tensor(normalizer['stats']['action']['std']).float().reshape(1, -1)
    cover = run.level_cover(model, level); l1 = model.get_level(1)
    rng = np.random.default_rng(seed); wins = []
    with h5py.File(h5_path, 'r') as f:
        lengths, offsets = f['ep_len'][:], f['ep_offset'][:]
        for ep in rng.permutation(len(lengths)):
            t = (int(lengths[ep]) - 1) // frameskip + 1
            if t - 1 < (k + 1) * cover:
                continue
            off = int(offsets[ep])
            raw = torch.from_numpy(f['action'][off:off + (t - 1) * frameskip]).float()
            raw = torch.nan_to_num((raw - mean) / std, nan=0., posinf=0., neginf=0.).reshape(t - 1, -1).to(dev)
            tok = run.action_tokens(model, level, l1.action_embed(raw[None])[0].float())     # [T', A], each covers `cover` steps
            m = len(tok) - (k - 1) * cover
            if m <= 0:
                continue
            for st in rng.choice(m, min(40, m), replace=False):
                wins.append(tok[st:st + k * cover:cover])
            if len(wins) >= n:
                break
    w = torch.stack(wins[:n])                                                    # [n, k, A]
    return action_encoder(w[:, None])[:, 0].float()                              # [n, latent action dim]


def _droid_action_queue(model, level, action_encoder, k, csv_path, normalizer, n=4000, seed=0, fps=5):
    """DROID action queue from trajectory states at 5fps (no video decoding), analogous to action_queue()."""
    import numpy as np
    from droid_data import poses_to_diffs
    from stable_worldmodel.data.utils import get_cache_dir
    root = get_cache_dir() / 'droid'
    path = Path(csv_path)
    if not path.is_absolute():
        path = root / path
    with open(path) as f:
        samples = [str(root / line.split()[0]) for line in f if line.strip()]
    run = _experiment1()
    dev = next(action_encoder.parameters()).device
    mean = torch.as_tensor(normalizer['stats']['action']['mean']).float().reshape(1, -1)
    std = torch.as_tensor(normalizer['stats']['action']['std']).float().reshape(1, -1)
    cover = run.level_cover(model, level); l1 = model.get_level(1)
    rng = np.random.default_rng(seed); wins = []
    for ep in rng.permutation(len(samples)):
        p = Path(samples[int(ep)])
        if not p.is_dir():
            continue
        npz_path = p / 'trajectory.npz'
        if not npz_path.exists():
            continue
        with np.load(npz_path) as tr:
            states = np.concatenate([tr['cartesian_position'], tr['gripper_position'][:, None]], axis=1)
        # DROIDClipReader decodes videos tagged at 60 fps at 5 fps: every 3rd state index.
        idx = np.arange(0, len(states), 3)
        if len(idx) < 2:
            continue
        raw = torch.from_numpy(poses_to_diffs(states[idx])).float()
        raw = torch.nan_to_num((raw - mean) / std, nan=0., posinf=0., neginf=0.)
        with torch.no_grad():
            tok = run.action_tokens(model, level, l1.action_embed(raw.to(dev)[None])[0].float()).detach().cpu()
        m = len(tok) - (k - 1) * cover
        if m <= 0:
            continue
        for st in rng.choice(m, min(40, m), replace=False):
            wins.append(tok[st:st + k * cover:cover])
        if len(wins) >= n:
            break
    w = torch.stack(wins[:n]).to(dev)                                           # [n, k, A]
    return action_encoder(w[:, None])[:, 0].float().detach()                    # [n, latent action dim]


def load_stride_heads(train_cfg, model, level, heads_dir, strides, device, seed):
    """The stride predictors of `level` by stride: the checkpoint's own stride heads (heads_dir = 'model',
    trained with the model by level.stride_heads) or Experiment 1's predictor_k*.pt in heads_dir."""
    if str(heads_dir) == 'model':
        heads = {int(k): sp for k, sp in getattr(model.get_level(level), 'stride_heads', {}).items() if int(k) in strides}
        assert heads, f'the checkpoint has no level-{level} stride heads for strides {strides}'
        return heads
    made = _experiment1().make_models(train_cfg, device, seed, level, strides=strides)
    heads = {}
    for k in strides:
        path = Path(heads_dir) / f'predictor_k{k}.pt'
        if not path.exists():
            continue
        made[k].load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
        heads[k] = made[k]
    assert heads, f'no predictor_k*.pt for strides {strides} in {heads_dir}'
    return heads


def build_stride_levels(cfg, model, level, heads_dir, strides, device):
    """One JEPA per stride for `level`: the backbone's encoder of that level with the stride predictor
    (predictor, action encoder and action embedding) for that stride, plus its action queue. With the
    checkpoint's own heads, the level's own predictor also plans at its trained stride.
    stride.native_strides lists strides that must use the checkpoint's own predictor instead of a
    trained predictor_k*.pt from heads_dir (e.g. DROID native stride 3 plus a post-hoc stride 6)."""
    from omegaconf import OmegaConf
    from models.jepa import JEPA
    st = cfg.stride
    ckpt_dir = Path(str(cfg.policy)).parent
    if not OmegaConf.has_resolver('eval'):
        OmegaConf.register_new_resolver('eval', eval)                            # trusted local config only
    train_cfg = OmegaConf.load(st.get('config') or ckpt_dir / 'config.yaml')
    normalizer = torch.load(ckpt_dir / 'normalizer.pt', map_location='cpu', weights_only=False)
    is_droid = str(train_cfg.data.dataset.get('type', '')) == 'droid'
    h5 = None if is_droid else Path(st.get('train_h5') or Path(str(cfg.cache_dir)) / f'{train_cfg.data.dataset.name}.h5')
    frameskip = int(train_cfg.data.dataset.level1.frameskip)
    native = model.get_level(level)
    native_stride = int(native.temporal_stride)
    native_strides = {int(k) for k in st.get('native_strides', [])}
    levels = {}
    if str(heads_dir) == 'model' and native_stride in strides:
        levels[native_stride] = native
    if str(heads_dir) != 'model' and native_stride in strides and native_stride in native_strides:
        levels[native_stride] = native
        native_strides = {native_stride}
    head_strides = [k for k in strides if k not in levels]
    if str(heads_dir) == 'model':
        loaded = load_stride_heads(train_cfg, model, level, heads_dir, strides, device, int(st.get('head_seed', cfg.seed)))
    elif head_strides:
        loaded = load_stride_heads(train_cfg, model, level, heads_dir, head_strides, device, int(st.get('head_seed', cfg.seed)))
    else:
        loaded = {}
    if is_droid and str(heads_dir) != 'model' and native_stride in strides and native_stride not in loaded and native_stride not in levels:
        levels[native_stride] = native
    for k, sp in loaded.items():
        if k in levels:
            continue
        jepa = JEPA(encoder=native.encoder, predictor=sp.predictor, action_embed=sp.action_embed, action_encoder=sp.action_encoder,
                    level=level, action_queue_size=4000, temporal_stride=k, temporal_window_size=1, target_length=2)
        jepa = jepa.to(device).eval().requires_grad_(False)
        if is_droid:
            csv_path = st.get('train_csv') or train_cfg.data.dataset.get('name', 'droid_paths_minus16_256p.csv')
            jepa.latent_action_queue = _droid_action_queue(model, level, jepa.action_encoder, k, csv_path, normalizer, n=4000,
                                                           seed=int(st.get('queue_seed', 0)), fps=int(train_cfg.data.dataset.fps))
        else:
            jepa.latent_action_queue = action_queue(model, level, jepa.action_encoder, k, h5, normalizer, frameskip)
        jepa.planning_context = 1
        q = jepa.latent_action_queue
        print(f'[stride] level {level} k={k}: predictor loaded, action queue {tuple(q.shape)} std {[round(v, 3) for v in q.std(0).tolist()]}', flush=True)
        levels[k] = jepa
    return levels


def build_multi_stride_solver(cfg, model):
    from omegaconf import DictConfig
    st = cfg.stride
    n_levels = model.num_levels
    level_models = [model.get_level(level) for level in range(1, n_levels + 1)]
    device = next(model.parameters()).device
    strides = [int(k) for k in st.get('strides', [2, 4, 8])]
    mode = str(st.mode)
    as_level = lambda key: int(str(key).replace('level', ''))
    heads = st.get('heads')
    if heads is None or st.get('native', False):
        heads = {}
    elif isinstance(heads, str):
        heads = {2: heads}                                           # a single directory: level 2
    else:
        heads = {as_level(k): str(v) for k, v in heads.items()}
    solvers = {1: hydra.utils.instantiate(cfg.solver.solvers.level1, model=StrideCost(model=level_models[0], upper_models=level_models[1:]))}
    level_strides = {}
    for level in range(2, n_levels + 1):
        native = level_models[level - 1]
        solver_cfg = cfg.solver.solvers[f'level{level}']
        solvers[level] = hydra.utils.instantiate(solver_cfg, model=LevelCostModel(model=native, upper_models=level_models[level:]))  # original path
        jepas = build_stride_levels(cfg, model, level, heads[level], strides, device) if level in heads else {int(native.temporal_stride): native}
        for k, jepa in jepas.items():
            cost = LevelCostModel(model=jepa, upper_models=[]) if level == n_levels else StrideCost(model=jepa, upper_models=level_models[level:])
            solvers[KEY * level + k] = hydra.utils.instantiate(solver_cfg, model=cost)
        level_strides[level] = sorted(jepas)
    thresholds = {}
    if mode == 'agree':
        raw = json.loads(Path(st.thresholds).read_text()) if isinstance(st.thresholds, str) else dict(st.thresholds)
        thresholds = {as_level(lv): {int(k): float(v) for k, v in dict(d).items()} for lv, d in raw.items()}
    fixed = st.get('fixed', 2)
    fixed = {as_level(k): int(v) for k, v in fixed.items()} if isinstance(fixed, (dict, DictConfig)) else {level: int(fixed) for level in level_strides}
    metric = str(st.get('metric', 'raw'))
    if metric not in ('raw', 'relative'):
        raise ValueError(f"stride.metric must be 'raw' or 'relative'; got {metric!r}")
    print(f'[stride] mode {mode}; strides per level {level_strides}; fixed {fixed if mode == "fixed" else "-"}; '
          f'metric {metric}; thresholds {thresholds or "-"}', flush=True)
    return MultiStrideSolver(solvers, level_models, level_strides=level_strides, mode=mode, fixed=fixed, thresholds=thresholds, log_dir=st.get('log'),
                             parallel=bool(st.get('parallel', True)), lazy=bool(st.get('lazy', True)), metric=metric)


def choose(plans, hops, units, mode, fixed, thresholds, reference=None, metric='raw', return_relative=False):
    """Stride per environment at one level, and each stride's disagreement with its half stride.

    plans[k]: [n, H_k + 1, D] predicted states of the stride-k plan (index 0 = current state).
    hops[k]:  [n] hops the stride-k plan uses per environment.  units: [n] steps (of the level below) to cover.
    reference[k]: [n, D] where the level below gets to in k steps (MultiStrideSolver._below_reference), for a
    stride compared with that instead of its half stride.
    metric: 'raw' compares the mean squared latent disagreement; 'relative' divides it by the squared
    distance the stride-k plan itself moves from the current state (dimensionless threshold).
    A stride fits an environment if k <= units. The shortest stride is the fallback.
    """
    if metric not in ('raw', 'relative'):
        raise ValueError(f"metric must be 'raw' or 'relative'; got {metric!r}")
    ks = sorted(plans); low = ks[0]; n = len(units)
    fits = {k: (units >= k) | (k == low) for k in ks}
    dis = {}
    for k in ks:
        h = k // 2
        if reference and k in reference:
            d = (plans[k][:, 1].float() - reference[k].float()).square().mean(-1)
            dis[k] = torch.where(fits[k], d, torch.full_like(d, float('inf')))
        elif k > low and k % 2 == 0 and h in plans and plans[h].shape[1] > 2:
            d = (plans[k][:, 1].float() - plans[h][:, 2].float()).square().mean(-1)
            dis[k] = torch.where(fits[k] & (hops[h] >= 2), d, torch.full_like(d, float('inf')))
    rel = {}
    for k, d in dis.items():
        move = (plans[k][:, 1].float() - plans[k][:, 0].float()).square().mean(-1).clamp(min=1e-8)
        rel[k] = d / move
    active = rel if metric == 'relative' else dis
    chosen = torch.full((n,), low, dtype=torch.long)
    if mode == 'fixed':
        for k in ks:                                                 # ascending: the largest fitting stride <= fixed wins
            if k <= fixed:
                chosen = torch.where(fits[k], torch.full_like(chosen, k), chosen)
    elif mode == 'agree':
        for k in sorted(active):                                     # ascending: the longest agreeing stride wins
            chosen = torch.where(active[k] <= thresholds.get(k, float('-inf')), torch.full_like(chosen, k), chosen)
    return (chosen, dis, rel) if return_relative else (chosen, dis)


class MultiStrideSolver(HierarchicalSolver):
    def __init__(self, level_solvers, level_models, *, level_strides, mode, fixed, thresholds, log_dir=None, parallel=True, lazy=True, metric='raw'):
        super().__init__(level_solvers=level_solvers, level_models=level_models)
        assert mode in ('fixed', 'agree', 'record')
        assert metric in ('raw', 'relative')
        self.parallel = bool(parallel)                               # plan a level's strides concurrently
        self.lazy = bool(lazy)                                       # agree mode: plan a shorter stride only when needed
        self.metric = metric
        self.level_strides, self.mode, self.fixed, self.thresholds = dict(level_strides), mode, dict(fixed), dict(thresholds)
        self.n_levels = len(level_models)
        self.cover = {2: 1}                                          # level-1 steps per step of the level below `level`
        for level in range(3, self.n_levels + 1):
            self.cover[level] = self.cover[level - 1] * int(level_models[level - 2].temporal_stride)
        self.log_path = None
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            self.log_path = Path(log_dir) / f'stride_log_{os.getpid()}.jsonl'

    def configure(self, *, action_space, n_envs, config):
        self._n_envs, self._config = n_envs, config
        self._action_dim = int(np.prod(action_space.shape[1:]))
        for key, solver in self.level_solvers.items():
            level = key if key < KEY else key // KEY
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

    def _plan(self, level, strides, target, steps, info_dict, obs, steps_taken, eval_budget):
        """Plan `level` toward `target` with each stride. steps: [n] level-1 steps to cover."""
        top = level == self.n_levels
        cfg = self._level_plan_config(level)
        units = torch.div(steps, self.cover[level], rounding_mode='floor').clamp(min=1)     # steps of the level below
        hops = {k: torch.div(units + k - 1, k, rounding_mode='floor').clamp(min=1) for k in strides}   # ceil(units / k)

        def plan(k):
            info = dict(info_dict)
            info['embed_0'] = obs[f'embed_{level}']
            info['action_cost_weight'] = cfg.action_cost_weight
            info['goal_embed_0'] = target
            if top:
                info['goal_embed_0_level'] = level
                info['goal_embed_0_in_upper_space'] = False
            else:
                info['goal_embed_0_in_upper_space'] = True
                info['goal_step'] = hops[k].to(target.device)
            with torch.enable_grad():                                # grad mode is per thread
                res = self.level_solvers[KEY * level + k].solve(info_dict=info, planning_horizon=int(hops[k].max()),
                                                                steps_taken=steps_taken, eval_budget=eval_budget)
            return res['predictions']['predicted_embed_0']           # [n, H + 1, D], cpu

        # The strides are independent until they are compared: each has its own solver, actions and generator,
        # so planning them concurrently gives the same plans as one after another.
        if self.parallel and len(strides) > 1:
            with ThreadPoolExecutor(max_workers=len(strides)) as pool:
                plans = dict(zip(strides, pool.map(plan, strides)))
        else:
            plans = {k: plan(k) for k in strides}
        return plans, hops, units

    def _solve_below(self, level, start, target, n_hops, info_dict, steps_taken, eval_budget):
        """The level below `level`, at its shortest stride, planned n_hops of its steps from `start` toward
        `target` (a state of `level`). Returns its predicted states [n, n_hops + 1, D], cpu."""
        lower = level - 1
        info = dict(info_dict)
        info['embed_0'] = start
        info['action_cost_weight'] = self._level_plan_config(lower).action_cost_weight
        info['goal_embed_0'] = target
        info['goal_embed_0_in_upper_space'] = True
        info['goal_step'] = torch.full((len(target),), n_hops, dtype=torch.long, device=target.device)
        solver = self.level_solvers[1 if lower == 1 else KEY * lower + min(self.level_strides[lower])]
        with torch.enable_grad():
            res = solver.solve(info_dict=info, planning_horizon=n_hops, steps_taken=steps_taken, eval_budget=eval_budget)
        return res['predictions']['predicted_embed_0']

    def _below_reference(self, level, plans, have, info_dict, obs, steps_taken, eval_budget):
        """Where the level below gets to in k of its steps, for each planned stride k of `level` whose half is
        not among the level's strides: it plans to the shortest stride's first subgoal, then on toward its
        second, and the state k steps in is encoded by this level. {k: [n, D]}, cpu."""
        low = min(self.level_strides[level]); lower = level - 1
        todo = [k for k in plans if low < k <= 2 * low and k not in have and (k % 2 or k // 2 not in self.level_strides[level])]
        if not todo or low not in plans or plans[low].shape[1] <= 2:
            return {}
        if lower > 1 and min(self.level_strides[lower]) != int(self.level_models[lower - 1].temporal_stride):
            return {}
        key = f'embed_{lower}'; here = obs[key]; device = here.device
        sub = lambda j: plans[low][:, j:j + 1].clone().to(device)
        first = self._solve_below(level, here, sub(1), low, info_dict, steps_taken, eval_budget)
        onward = self._solve_below(level, first[:, low:low + 1].clone().to(here), sub(2), low, info_dict, steps_taken, eval_budget)
        up = lambda x: self.level_models[level - 1].encode({key: x.to(here)[:, None]}, key=key, chunk_temporal_inputs=True,
                                                           temporal_stride=1)['embed_0'][:, 0].float().cpu()
        with torch.no_grad():
            return {k: up(onward[:, k - low]) for k in todo}

    def _plan_agree(self, level, strides, low, *args):
        """Agree mode: plan the two longest strides, then a shorter one only while some environment's longer strides
        all disagree. A stride is chosen without the plans below its half stride, so the choice is the same."""
        order = sorted(strides, reverse=True)
        plans, hops, units = self._plan(level, order[:2], *args)
        reference = {}
        for k in [*order[2:], None]:
            reference.update(self._below_reference(level, plans, reference, *args[2:]))
            chosen, dis, rel = choose(plans, hops, units, 'agree', low, self.thresholds.get(level, {}), reference,
                                      metric=self.metric, return_relative=True)
            if k is None or bool((chosen > min(plans)).all()):
                break
            more, more_hops, _ = self._plan(level, [k], *args)
            plans.update(more); hops.update(more_hops)
        return plans, hops, units, chosen, dis, rel

    def solve(self, info_dict, steps_taken, eval_budget):
        N = self.n_levels
        schedules = self._horizon_schedules(eval_budget=eval_budget)
        call = planning_call_index(replanning_interval=self._replanning_interval(), steps_taken=steps_taken)
        h_top = int(schedules[N][call])
        if h_top == 1:                                               # one top-level hop left: the original planner's path
            self._log(call=call, steps_taken=steps_taken, upper_skipped=True)
            return super().solve(info_dict, steps_taken, eval_budget)

        obs = self._encode_all_levels(info_dict=info_dict, key='pixels')
        goal = self._encode_all_levels(info_dict=info_dict, key='goal')
        n = self.n_envs
        device = goal[f'embed_{N}'].device
        lookahead = h_top * int(self.level_models[N - 1].temporal_stride) * self.cover[N]   # level-1 steps the top level looks ahead
        target = goal[f'embed_{N}']                                  # executed chain: target and level-1 steps to reach it
        steps = torch.full((n,), lookahead, dtype=torch.long)
        cal_target, cal_steps = target, steps                        # record mode: a second chain along the longest strides
        row = dict(call=call, steps_taken=steps_taken, lookahead=lookahead, levels={}, **self._where(info_dict))

        for level in range(N, 1, -1):
            c = self.cover[level]; all_strides = self.level_strides[level]; low = min(all_strides)
            max_units = int(torch.div(steps, c, rounding_mode='floor').max())
            strides = [k for k in all_strides if k <= max_units] or [low]
            if self.mode == 'fixed':
                strides = sorted({max([k for k in strides if k <= self.fixed.get(level, low)] or [low])} | ({low} if n > 1 else set()))
            if self.mode == 'agree' and self.lazy:
                plans, hops, units, chosen, dis, rel = self._plan_agree(level, strides, low, target, steps, info_dict, obs, steps_taken, eval_budget)
            else:
                plans, hops, units = self._plan(level, strides, target, steps, info_dict, obs, steps_taken, eval_budget)
                reference = self._below_reference(level, plans, {}, info_dict, obs, steps_taken, eval_budget) if self.mode == 'agree' else None
                chosen, dis, rel = choose(plans, hops, units, self.mode, self.fixed.get(level, low), self.thresholds.get(level, {}), reference,
                                          metric=self.metric, return_relative=True)
            if self.mode == 'record':                                # disagreements along the longest-stride chain, where every stride fits
                if cal_target is not target:
                    cal_max = int(torch.div(cal_steps, c, rounding_mode='floor').max())
                    cal_plans, cal_hops, cal_units = self._plan(level, [k for k in all_strides if k <= cal_max] or [low], cal_target, cal_steps,
                                                                info_dict, obs, steps_taken, eval_budget)
                else:
                    cal_plans, cal_hops, cal_units = plans, hops, units
                _, dis, rel = choose(cal_plans, cal_hops, cal_units, 'record', low, {},
                                     self._below_reference(level, cal_plans, {}, info_dict, obs, steps_taken, eval_budget),
                                     metric=self.metric, return_relative=True)
                kmax = max(cal_plans)
                cal_target = cal_plans[kmax][:, 1].clone().to(device)[:, None]; cal_steps = torch.full((n,), kmax * c, dtype=torch.long)
            sub = torch.stack([plans[int(k)][i, 1] for i, k in enumerate(chosen.tolist())]).to(device)[:, None]   # [n, 1, D]
            if level == N:                                           # a one-hop top plan's only prediction should be the goal itself
                last = torch.tensor([int(hops[int(k)][i]) == 1 for i, k in enumerate(chosen.tolist())], device=device)
                if last.any():
                    sub[last] = goal[f'embed_{N}'][last].to(sub.dtype)
            row['levels'][str(level)] = dict(chosen=chosen.tolist(), units=units.tolist(),
                                             disagreement={str(k): [x if np.isfinite(x) else None for x in v.tolist()] for k, v in dis.items()},
                                             relative_disagreement={str(k): [x if np.isfinite(x) else None for x in v.tolist()] for k, v in rel.items()})
            target, steps = sub, chosen * c
        self._log(**row)

        cfg1 = self._level_plan_config(1)
        info1 = dict(info_dict)
        info1['embed_0'] = obs['embed_1']
        info1['action_cost_weight'] = cfg1.action_cost_weight
        info1['goal_embed_0'] = target
        info1['goal_embed_0_in_upper_space'] = True
        info1['goal_step'] = steps.to(device)
        res1 = self.level_solvers[1].solve(info_dict=info1, planning_horizon=int(steps.max()), steps_taken=steps_taken, eval_budget=eval_budget)
        return {'actions': res1['actions']}

class DroidOpenLoopMultiStrideSolver(HierarchicalSolver):
    """Open-loop DROID planner with multiple upper-level strides.

    Each candidate stride k plans the full 36-step window as 36 // k level-2 hops toward the goal.
    One plan is selected by stride.mode (fixed / agree / record); its 36 // k subgoals and latent
    actions become the level-1 plan's targets, and the level-2 stride-k JEPA encodes level-1's
    predicted states when scoring those subgoals. The native stride-3 path mirrors
    HierarchicalSolver.solve exactly (same info dicts, horizons, anchoring and solver call order).
    """

    def __init__(self, level_solvers, level_models, *, level_strides, mode, fixed, thresholds, log_dir=None, metric='raw'):
        super().__init__(level_solvers=level_solvers, level_models=level_models)
        if len(level_models) != 2:
            raise ValueError('DROID open-loop stride solver supports exactly 2 levels')
        if mode not in ('fixed', 'agree', 'record'):
            raise ValueError(f"stride.mode must be fixed, agree or record; got {mode!r}")
        if metric not in ('raw', 'relative'):
            raise ValueError(f"stride.metric must be 'raw' or 'relative'; got {metric!r}")
        self.mode, self.fixed, self.thresholds = mode, dict(fixed), dict(thresholds)
        self.level_strides, self.metric = dict(level_strides), metric
        self.n_levels = 2
        self.log_path = None
        if log_dir:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            self.log_path = Path(log_dir) / f'stride_log_{os.getpid()}.jsonl'

    def _log(self, **row):
        if self.log_path is not None:
            with open(self.log_path, 'a') as f:
                f.write(json.dumps(row) + '\n')

    def _hops(self, k):
        h1 = int(self._level_plan_config(1).horizon)
        if k < 1 or h1 % k:
            raise ValueError(f'level-1 horizon {h1} must be a positive multiple of stride {k}')
        return h1 // k

    def configure(self, *, action_space, n_envs, config):
        from dataclasses import replace
        self._n_envs, self._config = n_envs, config
        self._action_dim = int(np.prod(action_space.shape[1:]))
        self.level_solvers[1].configure(action_space=action_space, n_envs=n_envs,
                                        config=self._level_plan_config(1), level=1)
        for k in self.level_strides[2]:
            hops = self._hops(k)
            level_cfg = replace(self._level_plan_config(2), horizon=hops, num_subgoals=hops)
            self.level_solvers[KEY * 2 + k].configure(action_space=action_space, n_envs=n_envs,
                                                      config=level_cfg, level=2)

    def _plan_stride(self, k, target, info_dict, obs, steps_taken, eval_budget):
        hops = self._hops(k)
        cfg = self._level_plan_config(2)
        info = dict(info_dict)
        info['embed_0'] = obs['embed_2']
        info['action_cost_weight'] = cfg.action_cost_weight
        info['goal_embed_0'] = target
        info['goal_embed_0_level'] = 2
        info['goal_embed_0_in_upper_space'] = False
        info['dense_upper_goal_projection'] = False
        solver = self.level_solvers[KEY * 2 + k]
        with torch.enable_grad():
            return solver.solve(info_dict=info, planning_horizon=hops, steps_taken=steps_taken,
                                eval_budget=eval_budget)

    def solve(self, info_dict, steps_taken, eval_budget):
        obs = self._encode_all_levels(info_dict=info_dict, key='pixels')
        goal = self._encode_all_levels(info_dict=info_dict, key='goal')
        h1 = int(self._level_plan_config(1).horizon)
        target = goal['embed_2']
        n = target.shape[0]
        all_strides = list(self.level_strides[2])
        low = min(all_strides)
        if self.mode == 'fixed':
            fixed = self.fixed.get(2, low)
            candidates = [max([k for k in all_strides if k <= fixed] or [low])]
        else:
            candidates = all_strides
        results = {}
        for k in candidates:
            results[k] = self._plan_stride(k, target, info_dict, obs, steps_taken, eval_budget)
        plans = {k: results[k]['predictions']['predicted_embed_0'] for k in candidates}
        units = torch.full((n,), h1, dtype=torch.long)
        hops = {k: torch.full((n,), self._hops(k), dtype=torch.long) for k in candidates}
        row = dict(call=0, steps_taken=steps_taken, lookahead=h1, levels={})
        if self.mode == 'fixed':
            chosen = torch.full((n,), candidates[0], dtype=torch.long)
            dis, rel = {}, {}
        else:
            chosen, dis, rel = choose(plans, hops, units, self.mode, self.fixed.get(2, low),
                                      self.thresholds.get(2, {}), metric=self.metric, return_relative=True)
            row['levels']['2'] = dict(
                chosen=chosen.tolist(), units=units.tolist(),
                disagreement={str(k): [x if np.isfinite(x) else None for x in v.tolist()] for k, v in dis.items()},
                relative_disagreement={str(k): [x if np.isfinite(x) else None for x in v.tolist()] for k, v in rel.items()},
            )
        self._log(**row)
        if len(set(chosen.tolist())) != 1:
            raise ValueError('DROID open-loop solver requires the same chosen stride across environments')
        k = int(chosen[0].item())
        res = results[k]
        pred = res['predictions']['predicted_embed_0']
        actions = res['actions']
        h2 = self._hops(k)
        next_goal = pred[:, 1:1 + h2].clone()
        next_action = actions[:, :h2].clone()
        if next_goal.shape[1] != h2 or next_action.shape[1] != h2:
            raise ValueError(f'Expected {h2} subgoals, got {next_goal.shape[1]} states and {next_action.shape[1]} actions')
        next_goal[:, -1] = goal['embed_2'].squeeze(1).to(next_goal.device)
        jepas = {k2: self.level_solvers[KEY * 2 + k2].model.model for k2 in all_strides}
        self.level_solvers[1].model.upper_models = [jepas[k]]
        cfg1 = self._level_plan_config(1)
        info1 = dict(info_dict)
        info1['embed_0'] = obs['embed_1']
        info1['action_cost_weight'] = cfg1.action_cost_weight
        info1['goal_embed_0'] = next_goal
        info1['goal_action'] = next_action
        info1['goal_embed_0_in_upper_space'] = True
        with torch.enable_grad():
            res1 = self.level_solvers[1].solve(info_dict=info1, planning_horizon=h1,
                                               steps_taken=steps_taken, eval_budget=eval_budget)
        return {'actions': res1['actions']}


def build_droid_multi_stride_solver(cfg, model):
    from omegaconf import DictConfig
    st = cfg.stride
    if model.num_levels != 2:
        raise ValueError('DROID open-loop stride solver supports exactly 2 levels')
    level_models = [model.get_level(1), model.get_level(2)]
    device = next(model.parameters()).device
    strides = sorted(int(k) for k in st.get('strides', [3, 6]))
    mode = str(st.mode)
    as_level = lambda key: int(str(key).replace('level', ''))
    heads = st.get('heads')
    if heads is None or st.get('native', False):
        heads = {}
    elif isinstance(heads, str):
        heads = {2: heads}
    else:
        heads = {as_level(k): str(v) for k, v in heads.items()}
    native = level_models[1]
    jepas = (build_stride_levels(cfg, model, 2, heads[2], strides, device)
             if 2 in heads else {int(native.temporal_stride): native})
    level_strides = {2: sorted(int(k) for k in jepas)}
    if mode == 'fixed':
        fixed_k = int(st.get('fixed', 3))
        if not any(k <= fixed_k for k in level_strides[2]):
            raise ValueError(f'stride.fixed={fixed_k} has no fitting stride in {level_strides[2]}')
    level1_cost = LevelCostModel(model=level_models[0], upper_models=[jepas.get(int(native.temporal_stride), native)])
    solvers = {1: hydra.utils.instantiate(cfg.solver.solvers.level1, model=level1_cost)}
    for k in level_strides[2]:
        cost = LevelCostModel(model=jepas[k], upper_models=[])
        solvers[KEY * 2 + k] = hydra.utils.instantiate(cfg.solver.solvers.level2, model=cost)
    thresholds = {}
    if mode == 'agree':
        raw = json.loads(Path(st.thresholds).read_text()) if isinstance(st.thresholds, str) else dict(st.thresholds)
        thresholds = {as_level(lv): {int(k): float(v) for k, v in dict(d).items()} for lv, d in raw.items()}
    fixed = st.get('fixed', 3)
    fixed = {as_level(k): int(v) for k, v in fixed.items()} if isinstance(fixed, (dict, DictConfig)) else {2: int(fixed)}
    metric = str(st.get('metric', 'raw'))
    print(f'[stride] DROID open-loop mode {mode}; strides {level_strides}; fixed {fixed if mode == "fixed" else "-"}; '
          f'metric {metric}; thresholds {thresholds or "-"}', flush=True)
    return DroidOpenLoopMultiStrideSolver(solvers, level_models, level_strides=level_strides, mode=mode,
                                          fixed=fixed, thresholds=thresholds, log_dir=st.get('log'), metric=metric)

