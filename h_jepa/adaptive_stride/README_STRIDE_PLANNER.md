# Multi-stride upper level in the planner (2-level models)

Tests, in closed-loop planning, whether the upper level can plan with longer strides than the one
the model was trained with, using the stride predictors of Experiment 1 (`adaptive_stride/run.py`).
Nothing is trained here. The model, its training code and `hierarchical_solver.py` are unchanged.

## What it does

`stride_solver.py` adds `MultiStrideSolver`, a subclass of `HierarchicalSolver`. At each planning call:

1. one upper-level planner per stride (2, 4, 8), each with that stride's Experiment 1 predictor,
   plans toward the goal over the same lookahead, with the planner's own cost and solver settings;
2. a stride is chosen (`stride.mode`):
   - `fixed`: always `stride.fixed`;
   - `agree`: the longest stride whose first landing point is within `stride.thresholds[k]` (mean
     squared latent distance) of where the next shorter stride's plan is after two hops; stride 2
     always qualifies;
   - `record`: execute stride 2 and log every stride's disagreement (for the thresholds);
3. the chosen plan's first landing point is the subgoal; level 1 plans that many steps toward it and
   is scored on that predicted state, encoded up to level 2.

Replanning interval and the end-of-episode horizon schedule are unchanged; when the schedule leaves
the upper level one hop, the original planner's code path runs. Stride 1 is not used (the planner
replans every 2 steps). Written for 2-level models.

`planning_eval.py` has two small additions: `build_solver` uses the new solver when the eval config has
a `stride` section, and `eval.shard=[i, n]` lets several processes share one evaluation.

## Running it (from `h_jepa/`)

`policy` is the backbone's object checkpoint (its `config.yaml` and `normalizer.pt` beside it),
`HEADS` the Experiment 1 `checkpoints/` directory, `OUT` the run's directory name under the checkpoint.

```bash
C="--config-name fourroom_l2 seed=42 policy=$CKPT +stride.heads=$HEADS"
# 1) thresholds: record on some tasks, then take a quantile
python eval.py $C output.dir=rec eval.num_eval=10 +stride.mode=record +stride.log=$RUN/rec/stride_log
python adaptive_stride/stride_thresholds.py $RUN/rec/stride_log thresholds.json
# 2) the agreement planner, or a fixed stride
python eval.py $C output.dir=agree +stride.mode=agree +stride.thresholds=$PWD/thresholds.json +stride.log=$RUN/agree/stride_log
python eval.py $C output.dir=fixed8 +stride.mode=fixed +stride.fixed=8
```

`+stride.native=true +stride.mode=fixed +stride.fixed=2` runs the new solver with the model's own
level-2 predictor (a check of the new code path against the original planner).
Each process needs about 2.6 GB of GPU memory. Tests: `python -m unittest adaptive_stride.test_stride_solver`.

## Results so far (FourRoom, Ricardo's 2-level backbone, seed 42, the 50 published tasks)

| Upper level | Success | Planning time, summed |
|---|---|---|
| Original planner (stride 2) | 84% | 213 min |
| Longest stride that agrees | 92% | 399 min |
| Fixed stride 8 | 90% | 185 min |

No pair differs significantly on 50 tasks (paired exact tests: p = 0.22, 0.55, 1.00). The agreement
arm used stride 8 on 52% of planning calls and did not choose shorter strides near doors.

## Known limits

- Thresholds were taken from the first 10 test tasks (no outcomes used); a separate task set in the
  published format could not be generated.
- "Agreement" compares independently optimised plans, not predictions over the same actions as in the
  offline experiments.
- Fixed stride 2 through the new solver reproduced the original planner's successes on the tasks
  checked, but step counts differed by a few steps; exact equivalence was not established.
- The action priors for each stride predictor are built at start-up from `fourroom_tp35_d1.h5`
  (`stride.train_h5` to override).
