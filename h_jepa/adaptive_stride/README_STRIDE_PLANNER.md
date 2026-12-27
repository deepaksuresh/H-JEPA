# Multi-stride upper levels in the planner

Tests, in closed-loop planning, whether an upper level can plan with longer strides than the one the
model was trained with, using stride predictors for that level: those of Experiment 1
(`adaptive_stride/run.py`, any level with `--level L`). Nothing is trained here. The model, its training
code and `hierarchical_solver.py` are unchanged.

## What it does

`stride_solver.py` adds `MultiStrideSolver`, a subclass of `HierarchicalSolver`. At each planning call,
from the top level down:

1. the level plans toward its target with every stride that fits the steps left to cover (2, 4, 8 by
   default), each stride with its own predictor and the planner's own cost and solver settings. The
   target is the goal at the top level and the subgoal handed down by the level above at the others,
   where this level's final predicted state is scored after encoding it one level up;
2. a stride is chosen (`stride.mode`):
   - `fixed`: the largest stride no greater than `stride.fixed` that fits;
   - `agree`: the longest stride whose first landing point is within `stride.thresholds[level][k]` of
     where the half-stride plan is after two hops; the shortest stride always qualifies. The distance is
     mean squared latent disagreement by default (`stride.metric=raw`); `stride.metric=relative` divides
     it by the squared distance the stride-k plan moves from the current state, giving a dimensionless
     threshold that transfers better across models and levels. Explicit thresholds are interpreted in
     the selected metric;
   - `record`: execute the shortest stride and log every stride's raw and relative disagreement (for the
     thresholds);
3. the chosen plan's first landing point is the target of the level below, which must reach it in that
   many of its own steps. Level 1 plans that many steps and is scored on that predicted state, encoded
   up to level 2.

A level without stride predictors uses the model's own predictor at its trained stride. Strides are
counted in steps of the level below (a level-3 stride of 8 is 16 level-1 steps with level-2 stride 2).
The replanning interval and the end-of-episode horizon schedule are unchanged; when the schedule leaves
the top level one hop, the original planner's code runs as is. Stride 1 is not used (the planner replans
every 2 steps).

`planning_eval.py` has two small additions: `build_solver` uses the new solver when the eval config has a
`stride` section, and `eval.shard=[i, n]` lets several processes share one evaluation (run once more
without it to write `metrics.yaml`).

## Running it (from `h_jepa/`)

`policy` is the model's object checkpoint, with its `config.yaml` and `normalizer.pt` beside it (for a
published checkpoint: `python adaptive_stride/dump_train_config.py fourroom_hjepa_l3 CKPT_DIR/config.yaml`).
Stride predictors for level L are trained with `python adaptive_stride/run.py --level L ...`; `HEADS` is
that run's `checkpoints/` directory. Results go to `<checkpoint dir>/<output.dir>/`.

```bash
C="--config-name fourroom_l2 seed=42 policy=$CKPT +stride.heads.level2=$HEADS"
# 1) thresholds: record on some tasks (25 by default in the sbatch wrapper), then take a robust
#    quantile (median of per-shard 0.7 quantiles) plus metadata with per-shard spread and bootstrap CI
python eval.py $C output.dir=rec eval.num_eval=25 +stride.mode=record +stride.metric=relative +stride.log=$RUN/rec/stride_log
python adaptive_stride/stride_thresholds.py $RUN/rec/stride_log $RUN/thresholds.json --metric auto --method robust
# 2) the agreement planner (metric must match the calibrated one), or a fixed stride
python eval.py $C output.dir=agree +stride.mode=agree +stride.metric=relative +stride.thresholds=$RUN/thresholds.json +stride.log=$RUN/agree/stride_log
python eval.py $C output.dir=fixed8 +stride.mode=fixed +stride.fixed=8
```

`stride_thresholds.py` defaults to `--metric auto`: relative when all recording logs carry
`relative_disagreement`, raw for legacy logs (and explicit `--metric raw` reproduces the old thresholds);
`--method pooled` reproduces the old pooled estimator. It writes `thresholds.meta.json` (or `--meta`) with
sample counts, per-shard quantiles, bootstrap 95% CI, acceptance fraction and warnings. The
`run_stride_eval*.sbatch` wrappers reject unusable/degenerate thresholds before `agree`, flag `rec`
success rates below `REC_MIN_SUCCESS` (10%) as low-confidence, and can re-derive thresholds for resumed
runs (agree follows the metric in `thresholds.meta.json`, defaulting to raw for legacy thresholds).

More levels: add `+stride.heads.level3=DIR` (and so on) with the matching eval config (`fourroom_l3`).
For a model trained with stride heads (`README_STRIDE_TRAINING.md`), `+stride.heads.level2=model` takes
the level's stride predictors from the checkpoint itself instead of an Experiment 1 directory.
`+stride.native=true +stride.mode=fixed +stride.fixed=2` runs the new solver with the model's own
predictors at every level, as a check of the new code path. Each process needs about 2.6 GB of GPU
memory. Tests: `python -m unittest adaptive_stride.test_stride_solver`.

A level's strides are planned concurrently (one thread per stride; each has its own solver, actions and
random generator, so the plans are the same as when planned one after another, which
`+stride.parallel=false` does). In a single evaluation process this saves up to about 40% of the upper
level's planning time in agreement mode, where the stride-2 plan is the longest of the three; when many
evaluation processes already share one GPU it saves little.

In agreement mode a shorter stride is planned only when it is needed: the two longest strides first, then
the next one down only if some environment's longer strides all disagree (`+stride.lazy=false` plans every
stride at every call). The stride chosen is the same, since a stride is accepted or rejected without the
plans below its half stride; a stride that was not planned has no disagreement in the log for that call.

A stride whose half is not among the level's strides (3 with `+stride.strides=[2,3]`) is compared with the
level below instead: `README_STRIDE_TRAINING.md`, "Evaluating the checkpoint".

Strides share no computation otherwise: each predictor jumps its whole stride in one call, and each plan
is computed once and used both as a candidate and as the reference for the stride above it.

## Results (FourRoom Distractors, the 50 published tasks)

Two-level models of seeds 42 to 44 with their Experiment 1 level-2 predictors; thresholds from a
recording run on the first 10 tasks of each seed.

| Seed | Original planner (stride 2) | Longest stride that agrees | Fixed stride 8 |
|---|---|---|---|
| 42 | 42 / 50 | 46 / 50 | 45 / 50 |
| 43 | 46 / 50 | 48 / 50 | 47 / 50 |
| 44 | 46 / 50 | 45 / 50 | 46 / 50 |
| Pooled | 134 / 150 (89.3%) | 139 / 150 (92.7%) | 138 / 150 (92.0%) |

Exact paired tests on the 150 tasks: agreement against the original planner, 13 tasks to 8, p = 0.38;
fixed 8 against the original planner, 15 to 11, p = 0.56; agreement against fixed 8, 8 to 7, p = 1.00.
So long strides plan as well as stride 2 here, with no distinguishable gain, and choosing by agreement is
not distinguishable from always taking the longest stride. The agreement planner used stride 8 on 52 to
58% of its planning calls and stride 2 on 9 to 17%; on seed 42 it did not choose shorter strides near
doors (mean stride 5.6 there against 5.7 in open space) and chose longer ones near walls (6.3). Summed
planning time on seed 42: 213 minutes for the original planner, 399 for agreement, 185 for fixed 8.

Three-level model (published checkpoint, seed 42, level-3 predictors trained with `run.py --level 3`):
only the code paths were checked, not planning benefit. With tiny solver settings every mode (fixed 8, record,
agreement) ran with level-3 stride predictors and the model's own predictor at level 2. At full settings on
the first 10 tasks, the new solver with the model's own predictors at both upper levels solved 10 of 10,
as did the original planner (mean steps 175 and 169). The level-3 predictors' calibration errors were
0.009, 0.017, 0.049 and 0.151 for strides 1, 2, 4 and 8. No 50-task comparison was run at three levels.
As a regression of the level-generic code at two levels, fixed stride 8 on seed 42's first 10 tasks gave
9 and 10 successes in two identical runs, against 8 with the first version of the solver.

## Known limits

- An evaluation is not reproducible run to run: the same command on the same 10 tasks gave 9 and then 10
  successes, with different step counts on every task. Single 50-task runs differing by less than about
  13 points should not be read as different. This also means the new solver cannot be shown to match
  the original planner step for step; with the model's own predictors it solved the same tasks on the
  sets compared.
- FourRoom leaves little headroom (about 90% for the original planner at 2 levels, 96% published at 3).
- Thresholds were taken from the first 10 test tasks of each seed (no outcomes used); a separate task
  set in the published format could not be generated.
- "Agreement" compares independently optimised plans, not predictions over the same actions as in the
  offline experiments.
- Replanning still happens every 2 steps, so a longer stride does not reduce the number of planning
  calls; the agreement mode plans every stride at every call.
- The action priors of each stride predictor are built at start-up from the training file named in the
  model's config (`stride.train_h5` to override).
- Only FourRoom has been run. The published Cube task is 4 level-1 steps long, too short for strides of
  4 or 8.
