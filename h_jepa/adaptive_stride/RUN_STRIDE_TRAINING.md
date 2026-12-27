# Run sheet: H-JEPA with stride heads, FourRoom, 2 and 3 levels

What to run, in order, to train H-JEPA with stride heads and evaluate it in planning. The feature and
its config are described in `README_STRIDE_TRAINING.md`; the planner in `README_STRIDE_PLANNER.md`.
This sheet covers the first two runs only: the 2-level and 3-level FourRoom Distractors models, seed 42.

## Goal

Stride-4 and stride-8 predictors trained after the fact on a frozen 2-level model (Experiment 1) plan as
well as the model's own stride-2 predictor on FourRoom (table under "Compare with"). Those predictors
never influenced the encoders. These runs train the same predictors inside the model, so that their
losses also reach the encoders, and ask two things:

1. 2 levels: does the model still plan as well with the original planner (no harm from the extra losses),
   and do the long strides plan as well as, or better than, the post-hoc ones?
2. 3 levels: the same, with heads on levels 2 and 3. Nothing comparable has been run at 3 levels.

Nothing else in training is changed: the configs are the published `fourroom_hjepa_l2` / `_l3` plus the
heads and the longer clip they need (4 and 7 changed settings respectively).

## Update 2026-12-25: fixed 4 on the existing models, and strides 2 and 3

Two sets of runs that do not depend on each other, so they can be queued together. Results as before:
the result folders beside each checkpoint on the Hub. Background and the numbers behind this are in
`EXPERIMENTS_STRIDE.md` (stage 1', "Probe", stage 1'').

### A. Fixed 4 on the stop-gradient models (evaluation only)

Fixed 8 helps on FourRoom at 2 levels and hurts on AntMaze. Fixed 4 shows whether a moderate stride
helps where 8 hurts. Same settings as the `fixed8` runs, with `+stride.fixed=4` and `output.dir=fixed4`:

| Model | Seeds |
|---|---|
| `ant_hjepa_l2_strides_sg_jz` | 42, 43, 44 |
| `ant_hjepa_l3_strides_sg_jz` | 42, 43, 44 |
| `fourroom_hjepa_l3_strides_sg_jz` | 43, 44 |

### B. Strides 2 and 3 on every upper level (training, then evaluation)

Every upper level offers its own stride 2 and a stride-3 head (in steps of the level below; a stride of
4 belongs to the next level up). The stop-gradient stays on. Stride 3 has no half stride, so the
agreement planner compares its subgoal with where the level below gets to in 3 steps: the level below
plans to the stride-2 subgoal, then one step on toward the next one, and that state is encoded by the
level above.

Train (batch 128, as the `_sg_jz` runs; seed 42 first, seeds 43 and 44 after if there is capacity):

```bash
S2='level2.stride_heads.strides=[3]'; S3='level3.stride_heads.strides=[3]'
python main_hjepa.py --config-name fourroom_hjepa_l2_strides seed=42 "$S2" output_model_name=fourroom_hjepa_l2_strides_s3_sg_jz
python main_hjepa.py --config-name ant_hjepa_l2_strides seed=42 "$S2" output_model_name=ant_hjepa_l2_strides_s3_sg_jz
python main_hjepa.py --config-name cube_hjepa_l2_strides seed=42 "$S2" output_model_name=cube_hjepa_l2_strides_s3_sg_jz
python main_hjepa.py --config-name fourroom_hjepa_l3_strides seed=42 "$S2" "$S3" output_model_name=fourroom_hjepa_l3_strides_s3_sg_jz
python main_hjepa.py --config-name ant_hjepa_l3_strides seed=42 "$S2" "$S3" output_model_name=ant_hjepa_l3_strides_s3_sg_jz
python main_hjepa.py --config-name cube_hjepa_l3_strides seed=42 "$S2" "$S3" output_model_name=cube_hjepa_l3_strides_s3_sg_jz
```

The clip is shorter than with strides 4 and 8 (the configs compute it from the strides), so memory is
not above the `_sg_jz` runs.

Evaluate each model as soon as it is trained (50 tasks, planner seed = model seed), here for FourRoom at
2 levels; at 3 levels add `+stride.heads.level3=model`, and use `cube_l2` / `ant_l2` / `..._l3` for the
other environments:

```bash
RUN="$HJEPA_HOME/ckpts/fourroom/fourroom_hjepa_l2_strides_s3_sg_jz/seed42"
P="--config-name fourroom_l2 seed=42 policy=$RUN/fourroom_hjepa_l2_strides_s3_sg_jz_object.ckpt"
C="$P +stride.heads.level2=model +stride.strides=[2,3]"

python eval.py $C output.dir=fixed3 eval.num_eval=2 +stride.mode=fixed +stride.fixed=3     # first: a 2-task check
python eval.py $P output.dir=orig
python eval.py $C output.dir=fixed3 +stride.mode=fixed +stride.fixed=3 +stride.log=$RUN/fixed3/stride_log
python eval.py $C output.dir=rec eval.num_eval=25 +stride.mode=record +stride.metric=relative +stride.log=$RUN/rec/stride_log
python adaptive_stride/stride_thresholds.py $RUN/rec/stride_log $RUN/thresholds.json --metric auto --method robust --meta $RUN/thresholds.meta.json
python eval.py $C output.dir=agree +stride.mode=agree +stride.metric=relative +stride.thresholds=$RUN/thresholds.json +stride.log=$RUN/agree/stride_log
```

Threshold calibration was stabilized on 2026-12-27: `run_stride_eval*.sbatch` now defaults `rec` to
`REC_TASKS=25`, calibrates relative disagreement by default when the new logs are present (legacy logs
stay raw), uses the robust median of per-shard 0.7 quantiles with `thresholds.meta.json` provenance, and
guards degenerate/low-success calibrations before running `agree` (see `README_STRIDE_PLANNER.md`).

`+stride.strides=[2,3]` is needed: the planner's default list is 2, 4, 8. `run_stride_eval.sbatch` needs
the two new modes (`fixed3`, and `fixed4` for part A) or these overrides passed through.

To expect:

- `record` and `agree` take longer than before. For each planning call the level below is planned two
  more times for the comparison (at 2 levels that is level 1, the slowest planner): in a 2-task check the
  number of solver calls was 32, against 23 for the 2/4/8 agreement planner and 14 for the original planner.
- At 3 levels, level 2 can use stride 3 whatever level 3 chooses (its subgoal is 4 or 6 level-1 steps away).
- Checked on our side: unit tests, 6 training steps on a CPU at 2 and 3 levels, and all four planners end
  to end on 2 FourRoom tasks at 2 and 3 levels on a CPU with untrained models. Not run: any GPU, AntMaze,
  Cube, a trained model.

## Update 2026-12-23: evaluate the stop-gradient models

**Done (2026-12-24):** every row of the table below is evaluated; results are in `EXPERIMENTS_STRIDE.md`,
stage 1'.

The stop-gradient models on the Hub (`*_strides_sg_jz`, `*_strides_sg`) had no planning evaluation.
They are evaluated with `run_stride_eval.sbatch` (section 6), one job per model and seed, with `MODES`
naming the planners: `orig` (the original planner), `fixed8`, `rec agree` (record on 10 tasks, set the
thresholds, then agreement):

```bash
ENV=cube LEVEL=2 MODES="orig fixed8 rec agree" sbatch -J cube-l2-sg experiments/stride_training/run_stride_eval.sbatch
```

Please run, in this order (planner seed = model seed):

| Order | Model | Seeds | Planners | Compare with (plain H-JEPA, original planner) |
|---|---|---|---|---|
| 1 | `fourroom_hjepa_l2_strides_sg_jz` | 42, 43, 44 | `orig` | 89.3% on our evaluation, 81.3 +/- 6.7 published |
| 2 | `cube_hjepa_l2_strides_sg_jz`; `cube_hjepa_l2_strides_sg` | 43, 44; 42 | `orig fixed8 rec agree` | 46.0% (published l2, seed 42, on the lift-start task; stage 4e) |
| 3 | `fourroom_hjepa_l2_strides_sg_jz` | 42, 43, 44 | `fixed8 rec agree` | order 1 |
| 4 | `fourroom_hjepa_l3_strides_sg_jz` | 43, 44 | `orig fixed8 rec agree` | 96.0 +/- 1.1 published |
| 5 | `ant_hjepa_l2_strides_sg_jz`, `ant_hjepa_l3_strides_sg_jz` | 42, 43, 44 | `orig fixed8 rec agree` | 39.3 and 73.3 published |
| 6 | `cube_hjepa_l3_strides_sg_jz` | 42, 43 | `orig fixed8 rec agree` | the published l3 model on the lift-start task (not run yet) |

The original planner answers the first question (does the stop-gradient bring the model back to plain
H-JEPA). Please upload the result folders beside each checkpoint as before. Cube is on the lift-start
carry-and-place task the eval configs now point to, so the published 47.3 does not apply; the controls
of seeds 43 and 44 on that task are needed for a three-seed comparison.

The long-stride planner has not run on AntMaze yet (level 1 uses proprioception there). Please try `fixed8` on
2 tasks first (`eval.num_eval=2`), and send the traceback if it fails.

When reading the AntMaze numbers: at 2 levels level 2 looks 18 level-1 steps ahead, so stride 8 plans 3
hops (24 steps) and looks further than the original planner; at 3 levels level 2 looks only 4 steps
ahead, so the long strides act at level 3 only.

On Cube the long strides have little room: the top level looks 8 level-1 steps ahead at 2 levels (stride
8 is one hop) and 4 level-2 steps at 3 levels.

## Update 2026-12-19: stop-gradient on the heads

The models trained with this sheet so far plan worse than H-JEPA (`EXPERIMENTS_STRIDE.md`, stage 1), so
the stride configs now set `stride_heads.detach: true`: the head losses no longer reach the encoders, and
the rest of the model trains as plain H-JEPA. Please rerun, in this order, with a new output name so the
earlier models on the Hub are not overwritten (the Hub folder is `<output_model_name>/seed<seed>`), and
with the batch settings used before:

```bash
python main_hjepa.py --config-name fourroom_hjepa_l2_strides seed=42 output_model_name=fourroom_hjepa_l2_strides_sg
python main_hjepa.py --config-name cube_hjepa_l2_strides seed=42 output_model_name=cube_hjepa_l2_strides_sg
python main_hjepa.py --config-name fourroom_hjepa_l3_strides seed=42 output_model_name=fourroom_hjepa_l3_strides_sg
```

Evaluations as in sections 4 and 5 with `_sg` in `RUN` and in the checkpoint name (FourRoom: original
planner, fixed 8, record, agreement; Cube: original planner only). The first number to look at is the
original planner: it should be back at the plain model's level. `stride_heads.detach=false` on a level
gives the earlier behaviour.

## Requirements

The H-JEPA environment of the published runs; branch `qiuyi/stride-training`; `$HJEPA_HOME` with
`fourroom_tp35_d1.h5`, `fourroom_tp35_d1_val.h5` and the FourRoom evaluation tasks
(`assets/eval_trajs/fourroom/`). Run everything from `h_jepa/`. Use a new seed directory or let the
config's own output name (`fourroom_hjepa_l<N>_strides`) keep these runs apart from the published ones.

## 1. Unit tests (seconds, CPU)

```bash
python -m unittest -v adaptive_stride.test_stride_heads adaptive_stride.test_stride_solver
```

18 tests. They cover the heads' geometry, the loss and its weight, that a config without heads is
untouched, the config checks (including `detach`), and the planner's stride choice. For the
end-of-training probing-eval DataLoader fix run `python -m unittest -v test_probing_eval_data` (3 tests).

## 2. GPU smoke (about 2 minutes each)

100 training steps with the real settings, no evaluations. Confirms the run starts, fits in memory at the
batch size you will use, and logs the head losses (`fit/stride4_loss_level2`, `fit/stride8_loss_level2`,
and for 3 levels also `..._level3`).

```bash
SMOKE="+trainer.max_steps=100 +trainer.limit_val_batches=2 planning_eval.enabled=false final_probing_decoding_eval.enabled=false hub.enabled=false"
python main_hjepa.py --config-name fourroom_hjepa_l2_strides seed=42 output_model_name=smoke_l2_strides $SMOKE
python main_hjepa.py --config-name fourroom_hjepa_l3_strides seed=42 output_model_name=smoke_l3_strides $SMOKE
```

Add the batch-size overrides from the next section if the published batch size does not fit.
`hub.enabled=false` keeps smoke runs off the Hub (see "Upload to the Hub").

## Batch size and memory

The heads make each clip longer (25 level-1 steps instead of 7 at 2 levels, 49 instead of 13 at 3) and add
predictors, so a step needs more memory than the published config. Measured on one A100 (40 GB),
bf16-mixed, 12 workers, peak memory of the training process:

| Config | Batch 32 | Batch 64 | Batch 128 (published) |
|---|---|---|---|
| `fourroom_hjepa_l2` | 7.6 GB | 15.0 GB | about 30 GB (ran) |
| `fourroom_hjepa_l2_strides` | 21.2 GB | 38.9 GB | out of memory on 40 GB; about 74 GB by extrapolation |
| `fourroom_hjepa_l3` | 11.8 GB | 21.9 GB | about 42 GB by extrapolation |
| `fourroom_hjepa_l3_strides` | 32.6 GB | out of memory on 40 GB; about 62 GB by extrapolation | about 120 GB by extrapolation |

So at batch 128 the 2-level run needs about 74 GB and the 3-level run does not fit on one 80 GB card.
The configs keep the published `loader.batch_size: 128`. Where that does not fit, these keep the run
closest to the published one, in order of preference:

1. **Several GPUs, 128 clips in total** (for example 2 x 64: `loader.batch_size=64 trainer.devices=2`).
   Each update still sees 128 clips, and SIGReg already averages its statistics across DDP ranks
   (`loss.py`). Not run by us.
2. **One GPU, smaller batch with accumulation** (`loader.batch_size=64 +trainer.accumulate_grad_batches=2`).
   Each update still uses 128 clips; SIGReg is then computed on 64 clips at a time, which differs from
   the published run. Ran here for 40 steps (batch 32, accumulation 2) without error.
3. **Do not** only lower `loader.batch_size`: the learning-rate schedule steps per epoch, so that doubles
   the number of updates per epoch at the same rates.

Speed on the shared 40 GB card, for orientation only: 3.1 steps/s for `fourroom_hjepa_l2` and 1.5 for
`fourroom_hjepa_l2_strides`, both at batch 64.

## Upload to the Hub

The stride configs push each finished run to the Hugging Face Hub (`hub.py`, settings in
`config/train/hub/adastride.yaml`): by default to the private repo `HJEPA-adastride/checkpoints`, under
`<model name>/seed<seed>/`, the layout already used there. Before starting a run:

```bash
export HF_TOKEN=...        # a token with write access to the repo, or run `hf auth login` once
```

- **What is uploaded,** when training and its end-of-training evaluations have finished: the final
  `<name>_object.ckpt`, `normalizer.pt`, `config.yaml`, `<name>_weights.ckpt` if the run wrote one, the
  result files of `planning_eval/`, `final_probing_decoding_eval/` and `orig/` (yaml, json, csv, txt; the
  `orig/` folder carries the Cube/AntMaze original-planner result from `run_stride_eval.sbatch`) and a
  short `README.md`. Not uploaded: the per-epoch models, `lightning_resume/`, the Hydra logs. The repo's
  `MANIFEST.csv` is not updated.
- **A check at the start.** The run first writes a one-line `.push_check` file to the same place, so a
  missing token or missing write access is reported in the first minute (`[hub] WARNING ...`). Training
  continues either way, and the final push removes the file.
- **A failed push never fails the run.** It prints the reason and the command that retries it, for example
  from a login node when the compute node has no network: `python hub.py <run directory>`.
- **Options:** `hub.enabled=false` (no upload), `hub.dry_run=true` (list the files, upload nothing),
  `hub.weights=all` (also every epoch's model), `hub.repo=<repo>` and `hub.path=<folder>` (elsewhere; a
  missing repo is created, private, if it is in your namespace).

The evaluations of sections 4 and 5 are run by hand after training and are not uploaded by this; please
send those as before, or add them to the same folder.

## 3. Train the 2-level model

```bash
python main_hjepa.py --config-name fourroom_hjepa_l2_strides seed=42
```

Writes to `$HJEPA_HOME/ckpts/fourroom/fourroom_hjepa_l2_strides/seed42/`: the object checkpoint
(`fourroom_hjepa_l2_strides_object.ckpt`), `config.yaml`, `normalizer.pt`, and, as in the published runs,
the end-of-training planning evaluation with the original planner (`planning_eval/.../metrics.yaml`).
That number is the first result: the original planner ignores the heads, so it measures only what the
extra losses did to the model.

## 4. Evaluate the 2-level model with its own stride heads

Same 50 tasks as the published evaluation. `policy` is the object checkpoint; results go to
`<checkpoint dir>/<output.dir>/metrics.yaml`, and with `stride.log` set, the stride chosen at every
planning call to `<...>/stride_log/`. Each process needs about 2.6 GB of GPU memory; add
`"+eval.shard=[i,n]"` to split one evaluation over n processes (run it once more without the option to
write `metrics.yaml`).

```bash
RUN="$HJEPA_HOME/ckpts/fourroom/fourroom_hjepa_l2_strides/seed42"
C="--config-name fourroom_l2 seed=42 policy=$RUN/fourroom_hjepa_l2_strides_object.ckpt +stride.heads.level2=model"

# fixed stride 8 (falls back to shorter strides when fewer than 8 steps of lookahead remain)
python eval.py $C output.dir=fixed8 +stride.mode=fixed +stride.fixed=8 +stride.log=$RUN/fixed8/stride_log

# longest stride whose plan agrees with the next shorter one: record on 10 tasks, set thresholds, run
python eval.py $C output.dir=rec eval.num_eval=10 +stride.mode=record +stride.log=$RUN/rec/stride_log
python adaptive_stride/stride_thresholds.py $RUN/rec/stride_log $RUN/thresholds.json
python eval.py $C output.dir=agree +stride.mode=agree +stride.thresholds=$RUN/thresholds.json +stride.log=$RUN/agree/stride_log
```

## 5. Train and evaluate the 3-level model

```bash
python main_hjepa.py --config-name fourroom_hjepa_l3_strides seed=42

RUN="$HJEPA_HOME/ckpts/fourroom/fourroom_hjepa_l3_strides/seed42"
C="--config-name fourroom_l3 seed=42 policy=$RUN/fourroom_hjepa_l3_strides_object.ckpt +stride.heads.level2=model +stride.heads.level3=model"
python eval.py $C output.dir=fixed8 +stride.mode=fixed +stride.fixed=8 +stride.log=$RUN/fixed8/stride_log
python eval.py $C output.dir=rec eval.num_eval=10 +stride.mode=record +stride.log=$RUN/rec/stride_log
python adaptive_stride/stride_thresholds.py $RUN/rec/stride_log $RUN/thresholds.json
python eval.py $C output.dir=agree +stride.mode=agree +stride.thresholds=$RUN/thresholds.json +stride.log=$RUN/agree/stride_log
```

At 3 levels a level-3 stride is counted in level-2 steps (stride 8 = 16 level-1 steps), and whatever
level 3 chooses, level 2 then chooses its own stride to reach that subgoal.

## 6. Cube and AntMaze, and the stride-head loss weight

The same three configs exist for the other two environments (`cube_hjepa_l{2,3}_strides`,
`ant_hjepa_l{2,3,4}_strides`; AntMaze's are `[4, 8]` on every upper level, built on the published
`ant_hjepa_l{2,3}` configs exactly as FourRoom's were built on `fourroom_hjepa_l{2,3}`), so the plain commands
are the same with a different config name:

```bash
python main_hjepa.py --config-name cube_hjepa_l2_strides seed=42       # 8 epochs
python main_hjepa.py --config-name ant_hjepa_l2_strides seed=42        # 5 epochs, 25k episodes
```

`stride_heads.weight` is the one knob the stage-3 plan asks for that no config already sets, and it is worth
sweeping before believing a stride result. A stride head scores states at 4x and 8x horizon through a
predictor trained for 2x, so its regression targets leave the encoder's own manifold further than the native
head's do; at weight 1.0 that error is backpropagated into the shared representation as though it were the
main objective. The published runs all used 1.0, so a model that gets *worse* than its control under the
original planner says nothing about whether the heads can select strides. Lower it and re-run:

```bash
# level 2 of Cube, three weights, each its own run directory and Hub path
python main_hjepa.py --config-name cube_hjepa_l2_strides seed=42        # weight 1.0, the published value
python main_hjepa.py --config-name cube_hjepa_l2_strides seed=42 \
       +level2.stride_heads.weight=0.25
```

**A weight arm needs its own `output_model_name`.** The run directory is `ckpts/${env}/${output_model_name}/seed${seed}`
(`cube.yaml:64`), so a bare `+level2.stride_heads.weight=0.25` writes into the *unweighted* config's directory.
That happened here on 2026-12-15: the w025 arm (job 56267, node01) and the w100 arm (job 56265, node16) both
trained into `data/ckpts/cube/cube_hjepa_l2_strides/seed42` for 33 minutes; the directory's `config.yaml` flipped
to weight 0.25, its `lightning_resume/last.ckpt` was written by both processes, and the wrapper's lock did not
catch it because the lock key is `$MODEL-seed$SEED`, derived from the `_w025` suffix the trainer never received.
Both arms were cancelled and restarted from clean directories with `output_model_name=$MODEL` (which the
training wrapper now always passes). If you drive an arm by hand, name the directory yourself.

**Stop-gradient stride heads.** The weight sweep showed that even `weight: 0.1` damages the backbone
(Cube original planner 2.0 / 2.0 / 12.0 % against the 64.0 % seed-42 control; stage 3a in
`EXPERIMENTS_STRIDE.md`). Feeding head gradients into the encoders was therefore dropped as the default:
all stride configs set `level<L>.stride_heads.detach: true`, which detaches the state embeddings and
lower-level action tokens fed to the heads, so head losses train only each head's own action encoder,
action embed and predictor. The wrapper defaults to `DETACH=1`, sets `detach=true` on every upper level,
passes the `_sg` output name so run dir, checkpoint and Hub path stay distinct, and `run_stride_eval.sbatch`
looks for the same `_sg` model. `DETACH=0` explicitly restores the legacy joint training (`detach=false`)
and the old unsuffixed names:

```bash
ENV=cube LEVEL=2 WEIGHT=0.1 MAX_BATCH=16 ...           # stop-gradient; run dir ..._w010_sg/seed42
DETACH=0 ...                                            # legacy joint heads; run dir ..._w010/seed42
python main_hjepa.py --config-name cube_hjepa_l2_strides seed=42 output_model_name=cube_hjepa_l2_strides_sg
```

Three environment-specific cautions, none of them about the model:

- **Cube and AntMaze can only be *evaluated* inside a container that carries an OpenGL stack.** They are
  OGBench MuJoCo environments, and `import mujoco` needs an EGL implementation; the cluster's image has a
  CUDA-only driver install with no libEGL/libGL, so a bare eval dies in `mujoco/egl/egl_ext.py` with
  `PLATFORM.EGL is None` (same on every node, and the reason `experiments/ant_eval_container.sbatch` exists).
  Two consequences: the training wrapper passes `planning_eval.enabled=false` for these two environments --
  `main_hjepa.py`'s end-of-training eval builds an environment and would throw in the last minutes of a long
  run -- and `run_stride_eval.sbatch` wraps its evals in `apptainer exec --nv ~/dev/tutorials/jsalt.sif`
  (`CONTAINER=1` by default for cube/ant, `CONTAINER=0` for FourRoom, which renders without MuJoCo). So for
  Cube and AntMaze the original-planner number comes from the new `orig` mode of the eval job, not from
  `planning_eval/` the way FourRoom's does:
  ```bash
  ENV=cube LEVEL=2 MODES=orig sbatch -J cube-l2-orig experiments/stride_training/run_stride_eval.sbatch
  ```
  It is cheap: the published controls on disk took 544 s for Cube's 50 tasks and 8,048 s for AntMaze's.
- **Cube now has a long-horizon lift-start carry-and-place task.** `cube_l{2,3,4}.yaml` use the Stage 4
  replacement task (`goal_offset_steps: 45`, `eval_budget: 100`, 50 tasks,
  `goal_offset_45_pickplace_lift_start_val.pt`, sampled with `cube_pickplace_lift_start`): each task starts
  at the first lifted frame of a `cube_single_expert_val` episode with the block already grasped/lifted
  (gripper contact >= 0.5) and asks for the released successful placement 45 steps later (horizontal
  start-goal displacement 0.043-0.482 m). Upper horizons still give l2/l3 8 and l4 16 level-1 steps of
  top-level lookahead, so stride-4/8 predictions fit in an upper plan. The Cube default `MODES` stays `orig`
  until stride-head runs on this task are evaluated; `MODES="fixed8 rec agree"` is the explicit override.
  Older control numbers in logs (Cube l2 64.0 / 34.0 / 40.0, l3 58.0 / 48.0 / 38.0 at seeds 42 / 43 / 44) are
  on the old 20-step pickup task and earlier Stage 4 baselines (H-JEPA l2/l3 seeds 42-44, H-JEPA l4 seed 42,
  HWM l2 seed 42, LeWM flat seed 42) were all 0/50 on the superseded pre-grasp 80-step pick-place task; neither
  must be compared directly against the replacement task. Published H-JEPA l2 seed42 scores nonzero on the
  replacement task (official `orig` rerun in `data/ckpts/cube/cube_hjepa_l2/seed42/orig/metrics.yaml`; the old
  pre-grasp 0.0 % result is preserved under `orig_pre_grasp_stage4a`). Remaining published models have not been
  re-baselined on the replacement task yet; do not attribute head effects from cross-task differences.
- **AntMaze can show long strides.** `ant_l2.yaml` plans 9 upper steps at stride 2 = 18 level-1 steps, so a
  stride-8 plan fits in one upper step and fixed-8/agree are real evaluations there; `ant_l3.yaml` plans 5
  level-2 steps = 20 level-1 steps. AntMaze's controls vary by 26 points across seeds, so treat a single-run
  difference under ~30 points as noise.

## Compare with

FourRoom, the 50 published tasks, planning success. Existing models, nothing trained with heads:

| Model | Original planner | Fixed stride 8 | Longest stride that agrees |
|---|---|---|---|
| 2 levels, seed 42, Experiment 1 predictors added after training | 84% | 90% | 92% |
| same, seed 43 | 92% | 94% | 96% |
| same, seed 44 | 92% | 92% | 90% |
| same, three seeds pooled (150 tasks) | 89.3% | 92.0% | 92.7% |
| 2 levels, published, three seeds | 81.3 +/- 6.7 | - | - |
| 3 levels, published, three seeds | 96.0 +/- 1.1 | - | - |

On the 150 pooled tasks no pair of columns differs significantly (exact paired tests: p = 0.38 to 1.00).

Two cautions when reading a new number against these:

- **An evaluation is not reproducible run to run.** The same command on the same 10 tasks gave 9 and then
  10 successes, with different step counts on every task (the distractors are not seeded per episode).
  On 50 tasks, differences below about 13 points between two single runs should not be read as real;
  repeat the evaluation or use more seeds.
- **FourRoom has little headroom,** above all at 3 levels.
- **Success at the full budget hides arrival time.** Most successes arrive in the last fifth of the
  210-step budget, so also compare success within tighter budgets, from the same runs:
  `python adaptive_stride/success_by_budget.py NAME=$RUN/agree/metrics.yaml NAME2=...` (table for the
  existing runs in `EXPERIMENTS_STRIDE.md`).

## Please send back

For each trained model: `config.yaml`, the training curves of `fit/loss_level*`, `fit/pred_loss_level*`,
`fit/sigreg_loss_level*` and `fit/stride*_loss_level*` (against the published run's curves if at hand),
the batch-size setting used, wall-clock time, and the `metrics.yaml` and `stride_log/` of every
evaluation above.

## Status of this code

Stage 3 trained the three joint Cube level-2 arms (weights 1.0 / 0.25 / 0.1, seed 42) to their final
checkpoints and evaluated each with the original planner in the mesa container: **2.0 / 2.0 / 12.0 %**
against the 64.0 % seed-42 control on the old task (controls 34.0 / 40.0 at seeds 43 / 44). All arms are
far below the lowest control, so the stage-3 gate failed and **AntMaze was not started** (if ever started,
keep its published 5-epoch recipe). Stage 4 replaced the Cube task with the lift-start carry-and-place task
and re-baselined published H-JEPA l2 seed42 at 46.0 %; see `EXPERIMENTS_STRIDE.md` for every result, gate
decision and Hub URL.

The Hub upload now works end to end for real runs: all three Cube arms were pushed to
`HJEPA-adastride/checkpoints/cube_hjepa_l2_strides{,_w025,_w010}/seed42` (77 files each, including
`orig/metrics.yaml`, final `*_object.ckpt` and config; no `.push_check` left). `hub.py` now includes
`orig/` result files so future Cube/AntMaze runs upload their original-planner metrics too.

Two code changes came out of these runs:

- **End-of-training probing crash fixed locally.** All three runs saved the final checkpoint and then
  failed in `FinalProbingDecodingEvalCallback.on_train_end` because the probing DataLoaders forked workers
  after CUDA was initialized (`DataLoader worker ... exited unexpectedly`). `final_probing_decoding_eval.py`
  now uses `multiprocessing_context: "spawn"` when `num_workers > 0`; `ColumnTransform` stores z-score
  mean/std tensors instead of local closures, and `HDF5Dataset.__getstate__`/`__setstate__` drop the open
  h5 handle for spawned workers. Verified by unit tests and a local Cube-validation spawn smoke
  (`num_workers=2`, two batches of 128). No `final_probing_decoding_eval/` output exists for those three
  runs yet; rerun it standalone when those probing/decoding numbers are wanted.
- **Stop-gradient stride heads.** Qiuyi's `stride_heads.detach: true` (set in every `*_strides` config)
  makes each head read its states and the lower level's action embeddings detached, so only the head
  modules learn from the head loss. The wrapper defaults to `DETACH=1`, overrides `detach=true` on every
  upper level and passes the `_sg` run/model name; `run_stride_eval.sbatch` follows the same `_sg` default.
  `DETACH=0` restores legacy joint training and the unsuffixed names. Unit-tested on CPU; the GPU smoke and
  l2/l3 seed 42-44 reruns for FourRoom, AntMaze and Cube use this setup. `README_STRIDE_TRAINING.md` lists
  what was and was not checked.
