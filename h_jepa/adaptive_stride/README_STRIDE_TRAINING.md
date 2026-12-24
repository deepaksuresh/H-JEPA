# Stride heads trained with the model

Experiment 1 (`adaptive_stride/run.py`) trains stride-k predictors on a frozen model. This option trains
them inside H-JEPA alongside the backbone. By default the heads are **stop-gradient**: the backbone
encoders are trained only by H-JEPA's own losses and the head losses reach no encoder.

## What it does

An upper level can have extra predictors ("stride heads"), one per configured stride k. A head predicts
the level's state k steps of the level below ahead. It has its own action encoder, action embedding and
predictor, built with the level's own architecture and `wm.history_size`, and is trained by teacher
forcing like the level's predictor: from the states z(t), z(t+k), z(t+2k) and, per hop, the k action
embeddings of the level below pooled by the head's action encoder, it predicts z(t+k), z(t+2k), z(t+3k).
The loss is the mean squared error against the level's encoded states.

With `detach: true` (set in every `*_strides` config, including AntMaze) a head reads its states and the
lower level's action embeddings detached: the head losses train only the head's own action encoder and
predictor, and the rest of the model trains as without heads. Without it (the default for configs that do
not set the flag, so old checkpoints behave as before), the head losses also reach this level's encoder,
the encoders below and the lower level's action encoder; models trained that way planned clearly worse
than H-JEPA on FourRoom and Cube (`EXPERIMENTS_STRIDE.md`, stage 1).
The encoders, each level's own predictor, SIGReg and the main loss are unchanged, and a config without
`stride_heads` trains exactly as before.

All of a level's heads are trained in the same step as the model: their losses are computed on the same
batch and go through one backward pass with the level's own loss. Their forward passes are not merged into
one batched call, because the heads differ in shape (a stride-k head pools k actions per hop) and the cost
of a step is the image encoder, not the predictors.

## Config

Inside a level's block of the training config:

```yaml
level2:
  stride_heads:
    strides: [4, 8]   # in steps of the level below; longer than the level's stride
    weight: 1.0       # split evenly over the level's heads and added to the level's loss
    detach: true      # the head losses do not reach the rest of the model (default: false)
```

Each head's loss is logged as `stride<k>_loss_level<L>` (unweighted). The heads are part of the level's
module (`model.get_level(L).stride_heads`), so they use the level's learning rate and are saved in the
object checkpoint.

Requirements, checked when the model is built: the level is an upper level with an action encoder,
`window_size: 1` and `wm.use_proprio: false`; every stride is longer than the level's stride. For a multiple
of the level's stride a head's states are taken from the level's existing sequence, before the level's
random crop; for any other stride (3 with a level stride of 2) the level's encoder is applied to the
states of the level below at the head's steps.

A stride-k head needs `history_size * k / stride` (rounded up) `+ 1` steps of its level, which must be set as the
level's dataset clip length (`data.dataset.level<L>.num_steps`); the example configs compute it from the
strides. If a batch is shorter, training stops with an error that states the required and the available
length.

## Training (from `h_jepa/`)

```bash
python main_hjepa.py --config-name fourroom_hjepa_l2_strides seed=42   # level 2: strides 4, 8
python main_hjepa.py --config-name fourroom_hjepa_l3_strides seed=42   # levels 2 and 3: strides 4, 8
python main_hjepa.py --config-name fourroom_hjepa_l4_strides seed=42   # levels 2, 3: strides 4, 8; level 4: stride 4
python main_hjepa.py --config-name cube_hjepa_l2_strides seed=42       # OGBench Cube, level 2: strides 4, 8
python main_hjepa.py --config-name cube_hjepa_l3_strides seed=42       # OGBench Cube, level 2: strides 4, 8; level 3: stride 4
```

These are `fourroom_hjepa_l{2,3,4}` plus the heads and the longer clip; everything else is inherited.
The configs set `detach: true`; the run sheet and wrapper pass a `_sg` output name so stop-gradient runs
write to `$HJEPA_HOME/ckpts/<env>/<env>_hjepa_l<N>_strides_sg/seed<S>/` and never overwrite the earlier
joint runs under `..._strides/seed<S>/`. `DETACH=0` on the wrapper restores the legacy joint name and
behavior.

## Longer clips

With history 3, a stride-8 head spans 24 steps of the level below: 25 level-1 steps at level 2, 49 at
level 3 and 97 at level 4. A FourRoom episode has 81 level-1 steps (401 environment steps at frameskip
5), so the 4-level example uses stride 4 at level 4. The whole model trains on the longer clip, which
leaves fewer clip start positions per episode:

| Config | Clip (level-1 steps) | Clip (environment steps) | Start positions per 401-step episode |
|---|---|---|---|
| `fourroom_hjepa_l2` | 7 | 35 | 367 |
| `fourroom_hjepa_l2_strides` | 25 | 125 | 277 |
| `fourroom_hjepa_l3` | 13 | 65 | 337 |
| `fourroom_hjepa_l3_strides` | 49 | 245 | 157 |
| `fourroom_hjepa_l4` | 25 | 125 | 277 |
| `fourroom_hjepa_l4_strides` | 49 | 245 | 157 |

OGBench Cube episodes have 41 level-1 steps (201 environment steps), which rules out a stride-8 head at
level 3 (49 level-1 steps); `cube_hjepa_l3_strides` uses stride 4 there.

| Config | Clip (level-1 steps) | Clip (environment steps) | Start positions per 201-step episode |
|---|---|---|---|
| `cube_hjepa_l2` | 7 | 35 | 167 |
| `cube_hjepa_l2_strides` | 25 | 125 | 77 |
| `cube_hjepa_l3` | 13 | 65 | 137 |
| `cube_hjepa_l3_strides` | 25 | 125 | 77 |

Stage 4's Cube eval task (`config/eval/cube_l2.yaml`, `config/eval/cube_l3.yaml`) is now the lift-start
carry-and-place task (`goal_offset_steps: 45`, `eval_budget: 100`,
`assets/eval_trajs/ogbench/goal_offset_45_pickplace_lift_start_val.pt`, sampled with
`cube_pickplace_lift_start`): each task starts at the first lifted frame of a `cube_single_expert_val`
episode (block already grasped/lifted, gripper contact >= 0.5) and asks for the released successful
placement 45 steps later, with horizontal start-goal displacement > 0.04 m. The earlier pre-grasp
pick-and-place tasks (`goal_offset_80_pickplace_val.pt`, sampled with `cube_pickplace_centered`) were a
zero floor for every published planner tested and were replaced; the old payload is kept in history and
its zero-floor baselines in `EXPERIMENTS_STRIDE.md` row 4b apply only to that superseded task. Upper
horizons give 8 level-1 steps of top-level lookahead at l2 and l3 (16 at l4), so strides 4 and 8 fit in one
upper plan. The Cube level-2 stride configs were trained on Cube data for the Stage 3 weight sweep; see
`EXPERIMENTS_STRIDE.md` row 3a for results and the failed gate. The replacement task's published H-JEPA l2
seed42 baseline is recorded in row 4e; the other published models have not been re-baselined on it yet.

Episodes shorter than the clip are not used. Each level's own loss still uses a random crop of
`history_size + rollout_n` steps of the clip, as before. The level-1 encoder runs only on the frames some
level or head reads, but that is more frames per clip than without heads: on average over the random
crops 11.5 instead of 6.0 (2 levels), 18.1 instead of 8.3 (3 levels) and 18.5 instead of 11.1 (4 levels),
computed from the clip geometry. The heads add about 5.0 M parameters each. A step therefore costs more
time and memory: at the published batch size of 128 the 2-level example needs about 74 GB of GPU memory
and the 3-level one about 120 GB (measured at batch 32 and 64 and extrapolated). `RUN_STRIDE_TRAINING.md`
has the measurements and the ways to keep 128 clips per update.

## Evaluating the checkpoint (from `h_jepa/`)

The original planner ignores the heads. `main_hjepa.py` runs it at the end of training; standalone:

```bash
CKPT="$HJEPA_HOME/ckpts/fourroom/fourroom_hjepa_l2_strides_sg/seed42/fourroom_hjepa_l2_strides_sg_object.ckpt"
python eval.py --config-name fourroom_l2 seed=42 policy="$CKPT" output.dir=eval_l2
```

The multi-stride planner (`README_STRIDE_PLANNER.md`) takes a level's stride predictors from the
checkpoint with `model` in place of an Experiment 1 directory. The level's own predictor is then the
planner at the level's trained stride (2), and the heads are the planners at their strides:

```bash
C="--config-name fourroom_l2 seed=42 policy=$CKPT +stride.heads.level2=model"
python eval.py $C output.dir=fixed8 +stride.mode=fixed +stride.fixed=8
# 3 levels: --config-name fourroom_l3 ... +stride.heads.level2=model +stride.heads.level3=model
```

With strides 2 and 3 (`+stride.strides=[2,3]`, a stride-3 head on the level), `agree` compares stride 3
with the level below instead of a half stride: the level below plans to the stride-2 plan's first subgoal
and on toward its second, and its state 3 steps in, encoded by the level, is the reference for the
stride-3 subgoal (`MultiStrideSolver._below_reference`). `record` logs that disagreement, so
`stride_thresholds.py` is used as before.

`record` and `agree` work as with Experiment 1 heads. As there, the planner reads `config.yaml` and
`normalizer.pt` beside the checkpoint and builds each head's action prior at start-up from the training
file (`stride.train_h5` to override). The planner rolls a head out from one state; a head trained with
history 3 sees that case as the first position of its history.

## What was checked, and what was not

Checked on a laptop CPU with the FourRoom validation file, batches of 2 clips and randomly initialised
models (`python -m unittest adaptive_stride.test_stride_heads adaptive_stride.test_stride_solver`, plus
`python -m unittest test_probing_eval_data` from `h_jepa/`):

- without `stride_heads`, `fourroom_hjepa_l2` gives bit-identical initial weights, losses and gradients
  before and after the change, on a fixed seed and batch;
- the example configs build, every head's loss is finite and decreases over 50 steps on one repeated
  batch, and the head losses alone give gradients in the level's encoder and the encoders below;
- the sparse level-1 encoding gives the same head inputs as encoding every frame;
- with `detach: true`, on the real `fourroom_hjepa_l2_strides`, `fourroom_hjepa_l3_strides` and
  `cube_hjepa_l2_strides` models and random tensors, the head losses give no gradient in any tensor
  outside the heads (210 to 216 tensors receive one without it), and `main_hjepa.py` runs 6 training
  steps and 1 validation step with `fourroom_hjepa_l2_strides` on a CPU. No model has been trained with it;
- strides off the level's steps (2026-12-25): with strides `[4, 8]` the old and the new code give identical
  outputs on the real 2- and 3-level FourRoom architectures (same random draws, sparse and dense level-1
  encoding); with `[3]` and `detach: true` no tensor outside the heads receives a gradient, and
  `main_hjepa.py` runs 6 training steps at 2 and 3 levels on a CPU. No model has been trained with stride 3;
- strides `[4]` alone work; a stride not longer than the level's stride and a clip that is too
  short are rejected with the errors above; a forward and backward pass runs with the Push-T, AntMaze and
  Cube configs on random tensors of their shapes;
- `detach` config validation works: with `detach: true` the head modules receive nonzero gradients from
  the head loss while the upper-level encoder and lower-level action encoder get none; with `detach: false`
  (or omitted, preserving old checkpoints) both get nonzero gradients;
- `main_hjepa.py` runs 4 training steps and 1 validation step with `fourroom_hjepa_l2_strides` (CPU,
  32-bit precision) and saves the checkpoint;
- a saved checkpoint with heads loads in the original planner and in the multi-stride planner with
  `stride.heads.level<L>=model`, and each completes one planning call on real frames (2, 3 and 4
  levels; no environment was run);
- the probing-eval DataLoader fix: `_loader_cfg` selects `spawn` when `num_workers > 0`,
  `ColumnTransform` is picklable and reproduces normalization, and `HDF5Dataset` pickles without its open
  h5 handle and reopens on access; a local spawn DataLoader smoke on `cube_single_expert_val` (2 workers,
  two batches of 128) passed;
- the Stage 4 pick-and-place samplers: `cube_pickplace_centered` finds pre-grasp starts and released,
  successful placement goals, rejects starts already at the goal, rejects missing columns and too-short
  episodes; `cube_pickplace_lift_start` finds lifted/grasped starts (block z >= start + 0.02, gripper
  contact >= 0.5) and requires a released successful placement 45 steps later with > 0.04 m horizontal
  start-to-goal displacement. Both generated their 50-task seed-42 payloads whose goals/starts were checked
  locally; `test_generate_dataset_eval_trajs.py` plus the existing targeted unit tests pass, and the Cube
  eval configs compose with the updated task path/offset/budget and horizons.
- the replacement lift-start Cube task has a nonzero published baseline: published H-JEPA l2 seed42 scored
  46.0 % (23/50, mean success step 29.7) in a diagnostic pass, and the official `orig` rerun is recorded in
  row 4e (one run; evals are not run-to-run reproducible).

Trained and evaluated: the Cube level-2 stride arms at weights 1.0 / 0.25 / 0.1 (seed 42) trained for 8
epochs to final checkpoints and scored **2.0 / 2.0 / 12.0 %** with the original planner against the
64.0 % seed-42 control (Stage 3 row 3a; all three final runs and `orig/metrics.yaml` are on
`HJEPA-adastride/checkpoints`, and the gate kept AntMaze blocked). The FourRoom Stage 1 l2/l3 seed-42 runs
were trained and evaluated as recorded in rows 1a/1b. See `EXPERIMENTS_STRIDE.md` for all numbers, gate
decisions and the Hub URLs.

Not checked yet:

- stop-gradient heads (`detach: true` in every stride config, wrapper `DETACH=1` default with `_sg` run
  names): unit-tested on CPU (head modules get gradients, backbone encoders get none), but not yet trained
  to completion under `detach: true`. `DETACH=0` keeps the legacy joint runs/names;
- the end-of-training final probing/decoding eval has not been rerun on a GPU checkpoint after the spawn
  fix, so the three completed Cube runs have no `final_probing_decoding_eval/` results;
- AntMaze stride runs were not started (failed gate; keep the published 5-epoch recipe if ever started);
- Cube stride 4/8 planning is possible on the Stage 4 lift-start carry-and-place task, but no stride-head
  model has been trained/evaluated on it yet; published H-JEPA l2 seed42 is the only published baseline
  rerun on the replacement task (row 4e), while the Stage 4b zero-floor baselines (H-JEPA l2/l3 seeds
  42-44, H-JEPA l4 seed 42, HWM l2 seed 42, LeWM flat seed 42) apply only to the superseded pre-grasp
  pick-and-place task;
- multiple devices were not checked, and closed-loop stride planning with trained heads has been run on
  FourRoom only. On one repeated batch all losses fall quickly whatever the quality of the
  representation, so decreasing losses show only that the optimisation is wired correctly.
