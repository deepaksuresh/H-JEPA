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
untouched, the config checks, and the planner's stride choice.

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
  result files of `planning_eval/` and `final_probing_decoding_eval/` (yaml, json, csv, txt), and a short
  `README.md`. Not uploaded: the per-epoch models, `lightning_resume/`, the Hydra logs. The repo's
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
- **Cube's published task is too short to use a long stride.** `cube_l{2,3}.yaml` plans 2 upper steps at stride
  2, which is 4 level-1 steps of lookahead, so `+stride.fixed=8` degenerates to the original planner and
  `agree` has only one hop of long stride to test. What Cube can measure is harm, which is why its default
  `MODES` is just `orig`. Judging Cube strides needs stage 4's longer pick-and-place task.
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

## Please send back

For each trained model: `config.yaml`, the training curves of `fit/loss_level*`, `fit/pred_loss_level*`,
`fit/sigreg_loss_level*` and `fit/stride*_loss_level*` (against the published run's curves if at hand),
the batch-size setting used, wall-clock time, and the `metrics.yaml` and `stride_log/` of every
evaluation above.

## Status of this code

Unit-tested and smoke-tested only. On a GPU it has run 60 training steps under the published settings
(bf16-mixed, 12 workers) at batch 32 and 64 for 2 levels and batch 32 for 3 levels; no model has been
trained with it, the loss weight (1.0) is untuned, and
multi-GPU training and resuming a run were not tried. The upload was exercised with a stand-in for the
Hub client and in dry-run mode at the end of a real (3-step) training run. Against the real Hub, creating
a private repo and uploading the small files worked; the upload of a model file was not completed (slow
connection), and nothing has been pushed to `HJEPA-adastride/checkpoints`. The start-of-run check will
show on the first real run whether the push works there. `README_STRIDE_TRAINING.md` lists exactly what was
and was not checked.
