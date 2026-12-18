# Stride experiments: plan and results

Living record of the multi-stride experiments on this branch. Update the status and results columns as
runs come in; add a dated line to the log at the bottom for every change of plan.

Related files: `RUN_STRIDE_TRAINING.md` (commands for the training runs), `README_STRIDE_TRAINING.md`
(stride heads in training), `README_STRIDE_PLANNER.md` (multi-stride planner and the results so far).

## The question

H-JEPA plans every upper level with stride 2 and gets reach from depth. Can an upper level also plan
with longer strides (4, 8), chosen per planning call, and does training the long-stride predictors inside
the model (so their losses reach the encoders) help or harm?

## Done

| # | Experiment | Result | Where |
|---|---|---|---|
| D1 | Planner with long strides, existing 2-level FourRoom models plus Experiment 1 predictors, seeds 42-44, 50 tasks each | Original planner 89.3%, fixed stride 8 92.0%, longest stride that agrees 92.7% of 150 tasks; no pair differs significantly (p = 0.38 to 1.00) | `README_STRIDE_PLANNER.md` |
| D2 | Same code on a 3-level FourRoom model (code paths only) | Every mode runs; with the model's own predictors the new planner and the original both solve 10 of 10 tasks | `README_STRIDE_PLANNER.md` |
| D3 | Training code with stride heads, smoke only | Off = bit-identical training; 2- and 3-level FourRoom configs run on a GPU under the published settings; memory measured | `RUN_STRIDE_TRAINING.md` |

Two facts from D1 that shape everything below: a planning evaluation is not reproducible run to run (the
same command gave 9 and then 10 of 10), and the 2-level FourRoom baseline alone moved from 84% to 92%
across seeds. Differences under about 13 points between two single 50-task runs are not evidence.

## Planned

Status: `todo`, `running`, `done`, `dropped`. Each stage starts only if the gate before it passes.

### Stage 1: FourRoom, 2 and 3 levels (the gate for everything after)

| # | Run | Config | Status | Original planner | Fixed 8 | Agreement | Notes |
|---|---|---|---|---|---|---|---|
| 1a | 2 levels, heads 4 and 8 on level 2, seed 42 | `fourroom_hjepa_l2_strides` | **done** (seed 42 only) | **52.0** | **82.0** | **80.0** | control: 84 / 90 / 92 (seed 42), 89.3 / 92.0 / 92.7 (three seeds). Trained at the published 128 clips/update (16x8), 37,779 updates, 7 epochs, 12 h 13 min, 40.1 GiB peak, no OOM. **Original planner clearly below its control**: 52.0 vs 86.0 on the same 50 tasks of the seed-42 no-heads run on disk (paired exact McNemar p = 0.0023; control-only 23, ours-only 6), and 52.0 vs the run sheet's 84 (-32 points = 4.5 SD). Fixed 8 and agreement both recover it: +30 over original (p = 0.00028) and +28 (p = 0.0013), and 82.0 / 80.0 are within noise of the control's 86.0. `rec` 50.0 on its own 10 tasks. Bundle `outbox/stride_training/l2_seed42/`: config.yaml, curves incl. the stride4/stride8 losses, metrics.yaml + stride_log + per-task chunks for every eval. |
| 1b | 3 levels, heads 4 and 8 on levels 2 and 3, seed 42 | `fourroom_hjepa_l3_strides` | **done** (seed 42 only) | **78.0** | **80.0** | **86.0** | control: 96.0 +/- 1.1 published (original planner). Trained at 128 clips/update (32x4), 21,412 updates, 7 epochs, 9 h 38 min, 26.1 GiB peak, no OOM. Original 78.0 is 18 points below the published 96.0 (-3.0 SD), but no pair of planners differs on these 50 tasks (exact paired p = 1.000, 0.424, 0.375), so the planner comparison at 3 levels is undecided on one seed. `rec` 90.0 on its own 10 tasks. No no-heads 3-level run is on disk here, so this level has no paired control. Bundle `outbox/stride_training/l3_seed42/`. |
| 1c | Seeds 43 and 44 of 1a and 1b, if GPUs allow | same | **running** (seed 43 submitted 2026-12-14, 44 behind it) | | | | three seeds make the gate decision much firmer, and it is now the priority: 1a's paired p = 0.0023 on one seed says "harmed", 1b says nothing on its own, and the gate's own rule is three seeds before the conclusion. Measured cost per extra seed: ~12 h 15 min (2 levels) + ~9 h 40 min (3 levels) of training plus ~1 h 20 min of evals each. |

What it can show: whether training with the heads harms the model (original planner clearly below its
control), and whether heads trained with the model plan better than ones added afterwards.

**Gate to stage 2 and beyond:** the original planner on the new models is not clearly below its control
(not 13 or more points below on a single seed; not significantly below on three). If it is, stop and
revisit the head loss weight (`stride_heads.weight`, untuned at 1.0) before any further training.

**Gate result, 2026-12-12: at 2 levels it is clearly below, on a paired test.** The original planner scores 52.0 % where the
same seed and config without heads scores 86.0 % on those same 50 task files (exact McNemar p = 0.0023), and the 3-level run's
78.0 % is 18 points under the published 96.0 %. So the reading the gate asks for is: training with `stride_heads.weight` = 1.0
did cost the original planner at 2 levels, while fixed-8 (82.0) and agreement (80.0) planning on the very same weights are back
within noise of the control. Two explanations survive and one seed cannot separate them - (a) the heads distort the stride-2
predictor while the long-stride heads are good, which is what the planner results suggest, or (b) the extra loss degrades the
model and long strides hide it - so the recommendation is 1c before anything beyond stage 1, and a weight below 1.0 if the
deficit repeats at seeds 43 and 44. For anyone comparing columns across levels: `rec` evaluates 10 tasks, not 50, and the
episode lists in `metrics.yaml` carry no task ids, so use the per-task chunk JSONs for paired tests.

**One deviation the 2026-12-12 runs did have, stated precisely because it is the one thing this sheet says accumulation
cannot equalise.** Both runs kept the published **128 clips per optimizer update** - so the update count and the learning-rate
horizon match the sheet (37,779 updates at 2 levels, 21,413 at 3, not the doubled schedule that lowering `loader.batch_size`
alone would have caused). But the update was assembled from micro-batches, `16 x 8` at 2 levels and `32 x 4` at 3, and SIGReg's
statistics are computed per micro-batch; the no-heads control that 52.0 was compared against trained 128 clips in one backward.
That is the sheet's own caveat ("SIGReg is then computed on 64 clips at a time, which differs from the published run") one step
further down, and it means the paired test holds the *schedule* fixed while changing the *granularity of the spread
regulariser* - so the level-2 deficit could in principle be that effect rather than the heads. What argues against it: the same
weights scored 82.0 under fixed-8 and 80.0 under agreement planning on those same 50 tasks, inside the control's range, so the
value function those planners read is not globally worse - the loss is concentrated in the decisions where the trained stride-2
head is consulted. Whether the two can be separated at all here is a memory question, not a willingness one: the sheet
extrapolates about 74 GB for a 128-clip backward at 2 levels, which a 95 GiB card should hold, while this cluster's own sizing
ladder measured 49 GiB *reserved* at 64 clips and stopped there (activation memory grows super-linearly in clips in flight, so
128 projects nearer 94 GiB). A `BATCH=128 ACCUM=1` attempt on a 6000-96 is therefore the single run that would settle both the
deficit's cause and whether the published configuration is reachable here; a 300-step memory probe is queued to find out the
second part cheaply. Seeds 43 and 44 will land on whatever card they get and record their micro-batch again in `.stride_batch`.

**Stage 3 gate result, 2026-12-18: all three Cube weight arms are far below the lowest control, so AntMaze stays blocked.**
At seed 42 the original planner scores **2.0 %** (w100), **2.0 %** (w025) and **12.0 %** (w010) on the same 50 tasks
where the no-heads control scores **64.0 %** (other controls 34.0 / 40.0 at seeds 43 / 44; paper 47.3 +/- 2.7).
Even w010 is 22 points below the lowest control (34.0) and 52 points below its own seed-42 control, while lowering the
weight from 1.0 to 0.25 changed nothing. The gate rule is therefore unambiguous: do **not** start AntMaze on this
result (keep Ant's published 5-epoch recipe if it is ever started). The two remaining routes are (i) the detached /
frozen-encoder head option (`level<L>.stride_heads.detach_encoder: true`, wrapper `DETACH=1`), which keeps head
losses out of the backbone, and (ii) Stage 4's longer Cube pick-and-place task, without which Cube stride 4/8 planning
cannot be judged at all. Joint heads through the encoder are dropped as a default (kept only as an ablation).

### Stage 2: FourRoom, 4 levels

| # | Run | Config | Status | Original planner | Fixed 8 | Agreement | Notes |
|---|---|---|---|---|---|---|---|
| 2a | 4 levels, heads 4 and 8 on levels 2 and 3, 4 on level 4, seed 42 | `fourroom_hjepa_l4_strides` | todo | | | | control: 80.0 +/- 4.0 published; stride 8 does not fit an episode at level 4 |

Low priority: the published 4-level model is below the 3-level one in every environment.

### Stage 3: the other environments, all depths

The plan used to read "AntMaze and Push-T first, then Cube", which assumed Stage 1 came back clean. It did
not: with the heads trained jointly at weight 1.0, the original planner scored **52.0 at seed 42 against that
model's own 86.0 control** and **44.0 at seed 43 against 96.0** (row 1a/1b), and `fixed8` and `agree` did not
recover it (56.0 / 50.0 at seed 43). So the first stage-3 job is not "does this transfer" but "is the joint
training itself the problem" -- and that question is asked on the cheapest environment that can answer it.

| # | Run | Config | Status | Result | Notes |
|---|---|---|---|---|---|
| 3a | Cube, 2 levels, stride-head weight sweep: 1.0 / 0.25 / 0.1 | `cube_hjepa_l2_strides` (+ `WEIGHT=0.25`, `WEIGHT=0.1`) | **done** | **w100 2.0 / w025 2.0 / w010 12.0** original planner (50 tasks); controls 64.0 / 34.0 / 40.0 seeds 42 / 43 / 44 (paper 47.3 +/- 2.7) | All three arms trained 8 epochs at seed 42 to a final object checkpoint (jobs 56369 / 56431 / 56506) and were evaluated in the mesa container by `orig` jobs 57036 / 57031 / 57037 (after fixing the harness's orig-mode overrides). Every arm is far below the lowest control (34.0): w100 and w025 are delta -62.0 against the seed-42 control 64.0, w010 is delta -52.0. A tenfold lower head weight still damages the backbone, so the cause is joint propagation of the head losses through the encoders, not the weight alone. History: the first w100/w025 attempts were cancelled after 33 min because both wrote the unweighted run directory (wrapper now always passes `output_model_name=$MODEL`; dirs wiped). The end-of-training probing eval crashed in all three runs before writing its results (forked DataLoader workers abort after CUDA initialization; fixed with spawn + picklable dataset/transform, see log). Hub: [w100](https://huggingface.co/HJEPA-adastride/checkpoints/tree/main/cube_hjepa_l2_strides/seed42), [w025](https://huggingface.co/HJEPA-adastride/checkpoints/tree/main/cube_hjepa_l2_strides_w025/seed42), [w010](https://huggingface.co/HJEPA-adastride/checkpoints/tree/main/cube_hjepa_l2_strides_w010/seed42) (77 files each, including `orig/metrics.yaml`; final probing/decoding eval absent).
| 3b | AntMaze, 2 / 3 / 4 levels | `ant_hjepa_l2_strides`, `ant_hjepa_l3_strides`, `ant_hjepa_l4_strides` | **blocked** (3a gate failed; not started) | | Do not start on the failed gate; if AntMaze is ever started, keep the published 5-epoch / 25k-episode recipe. published: 39.3 / 73.3 / 63.3; level 1 uses proprio (accepted by the head checks). Written as the published `ant_hjepa_l{2,3}` configs plus `strides: [4, 8]` on every upper level. Its task plans 9 upper steps at stride 2 = 18 level-1 steps, so unlike Cube, `fixed8` and `agree` are real evaluations there. Schedule: the published `ant_hjepa_l2` log's own bar denominator is **71,875 batches/epoch x 5 epochs**, so treat ~360k as the size of a level-2 run; the 5 x 25,000-episodes arithmetic that put "271k / 154k updates" here earlier is episode-derived and unverified against a trainer, the same mistake 3a just caught in Cube's number. The wrapper measures each run's real epoch length from its stream into `.stride_schedule`, which is what the watchdog should read |
| 3c | Push-T, 2 / 3 / 4 levels | to write | todo | | published: 45.3 / 17.3 / 0.7 |
| 3d | Cube, 3 levels | `cube_hjepa_l3_strides` | todo | | after 3a and after the task is changed (stage 4) |

Done before submitting: the configs compose (`--cfg job --resolve`), the level-2 clip arithmetic gives
`num_steps: 13` as expected, the Cube evaluation trajectories are staged and sha256-verified, and the
`ENV=cube` / `ENV=ant` GPU smokes trained 60 updates and wrote checkpoints (jobs 56236, 56237).

**Cube and AntMaze evaluations need the mesa container, and that changed where their numbers come from.**
`import mujoco` asks for an EGL implementation and the cluster image is a CUDA-only driver install with no
libEGL/libGL/libglvnd, so a bare eval dies in `mujoco/egl/egl_ext.py` with `PLATFORM.EGL is None` (measured on
node08 for both environments, jobs 56257/56258). This is why the published ant and cube evals were run through
`experiments/ant_eval_container.sbatch`. Consequences, both implemented: `run_stride_train.sbatch` now turns
`planning_eval.enabled=false` for any `ENV` but FourRoom -- otherwise the last minutes of a 15 h run throw an
ImportError -- and `run_stride_eval.sbatch` grew an `orig` mode (the original planner, no `+stride.*` keys at
all) and runs Cube and AntMaze through `apptainer exec --nv ~/dev/tutorials/jsalt.sif` by default, with
`CONTAINER=`/`SIF=` as the overrides. Verified end to end on the Cube control checkpoint: 2 tasks inside the
container, `eval rc=0`, `metrics.yaml` written (job 56261). Cost is not the problem either way -- the control
evals on disk say Cube's 50 tasks take 544 s and AntMaze's take 8,048 s.

What has NOT been measured is per-environment memory: the batch tiers in `run_stride_train.sbatch` are
FourRoom's plateaus, which fit Cube (also 224x224) and under-sell AntMaze (64x64), so an AntMaze run may use a
smaller micro-batch than its card could hold -- slower, not wrong.

`ENV=` and `WEIGHT=` are described in `RUN_STRIDE_TRAINING.md` section 6. The sweep pins `MAX_BATCH=16` so
every arm trains the same number of clips per SIGReg term whichever card it lands on; a pin of `BATCH=16`
alone would be honoured on a 24 GiB card and OOM there, which is the difference the ceiling encodes.

### Stage 4: Cube with real pick-and-place tasks

| # | Work | Status | Notes |
|---|---|---|---|
| 4a | Define longer-horizon Cube pick-and-place eval tasks (and fix the trajectory generator for long offsets) | **done** | Added sampling mode `cube_pickplace_centered` in `scripts/generate_dataset_eval_trajs.py`: it requires `privileged_block_0_pos`, `privileged_target_block_pos`, `proprio_gripper_contact`, and `success`; finds the grasp from the first lift and the first post-lift successful released placement near the target (within `pickplace_success_threshold`), centers the window on `(grasp + placement) // 2`, and requires a pre-grasp start outside 0.04 m of the goal and a released successful goal at/after placement near the target. On `cube_single_expert_val` with offset 80 it found 194 candidates (the 6 episodes whose start was already at the goal were rejected); seed 42 sampled 50 tasks into `assets/eval_trajs/ogbench/goal_offset_80_pickplace_val.pt` (`goal_offset_steps: 80`, `eval_budget: 120`, chunks of 80 frames): starts 6-10, grasps 26-30, placements 67-71, goals 85-89; all goals have `success=True`, gripper contact 0, block-to-target distance 0.0006-0.0249 m; all starts have `success=False`, contact 0, and block-to-goal distance 0.060-0.465 m. Updated `config/eval/cube_{flat,l2,l3,l4}.yaml` and the three `cube_l*_project.yaml` variants to the new payload/offset/budget. Hierarchical horizons now give 8 level-1 planning steps of top-level lookahead for l2 (`level2.horizon: 4`) and l3 (`level3.horizon: 2`, `level2.horizon: 4`), and 16 for l4 (`level4.horizon: 2`, `level3.horizon: 2`, `level2.horizon: 4`), so stride 4/8 planning is real; the flat and project configs keep their published level-1 horizon (their task/budget now match). Focused sampler tests added in `test_generate_dataset_eval_trajs.py`; 3 new tests plus 33 existing targeted tests pass, configs compose, and a fake-solver schedule check confirms the l2/l3/l4 horizon schedules. Superseded by 4d: the pre-grasp task and its `goal_offset_80_pickplace_val.pt` payload are kept for history, but the Stage 4 configs now point at the 45-step lift-start task. |
| 4b | Baselines of the published Cube models on the new tasks | **done (all tested 0.0)** | Published unchanged Cube checkpoints with the updated Stage 4a eval configs, original planner, 50 tasks each: H-JEPA l2 seeds 42 / 43 / 44 = **0.0 / 0.0 / 0.0 %**; H-JEPA l3 seeds 42 / 43 / 44 = **0.0 / 0.0 / 0.0 %**; H-JEPA l4 seed 42, HWM l2 seed 42 and LeWM flat seed 42 = **0.0 %** (0/50 each; `orig/metrics.yaml` beside each published checkpoint). A 2-task H-JEPA l2 spot check with `level2.horizon: 2` was also 0/2, so the horizon raise is not the obvious cause. HWM l3/l4 and the remaining seeds of H-JEPA l4 / HWM / LeWM were not queued after every completed 50-task run scored 0/50. The new task is a zero floor for the published planners and was replaced in 4d. |
| 4d | Diagnose the zero floor and replace the Cube task with lift-start carry-and-place | **done** | Diagnostics (H-JEPA l2 seed42, 2 tasks, Stage 4 config/horizon): old pickup under horizon 2 / budget 30 gave 1/2 (task 0 at step 14, matching the old published control), while the same task at budget 120 (h2 or h4) gave 0/2 because the decreasing-horizon schedule stays above horizon 1 longer; pre-grasp pick-place (offset 54 / budget 100) and a 3-step pre-grasp variant (offset 6 cm / budget 100) were 0/2; lift-start carry-and-place was nonzero (offset 45 / budget 100: 2/2 at steps 28 and 31; a 20 cm lateral pair: 1/2; grasp-start 6 cm pair: 1/2). Published Cube planning fails at pre-grasp acquisition on the harder lateral task, not at carry/place. Added `cube_pickplace_lift_start` in `scripts/generate_dataset_eval_trajs.py`: start at the first lifted frame (block z >= start + 0.02, gripper contact >= 0.5); the goal 45 steps later must be post-placement, released, `success=True`, and within 0.04 m of target; horizontal start-goal distance must exceed 0.04 m. Found 195 candidates on `cube_single_expert_val`; seed 42 sampled 50 tasks into `assets/eval_trajs/ogbench/goal_offset_45_pickplace_lift_start_val.pt` (`goal_offset_steps: 45`, `eval_budget: 100`, chunks of 45 frames): starts 30-33, lateral start-goal 0.043-0.482 m (median 0.209), all starts lifted with gripper contact 0.94-1.0 and `success=False`, all goals `success=True`, contact 0, target distance <= 0.022 m. Updated all seven Cube eval configs to the new payload/offset/budget; upper horizons are unchanged (8 level-1 steps at l2/l3 top, 16 at l4). Added the lift-start sampler test (4 sampler tests pass) and the payload SHA256 to `assets/eval_trajs/SHA256SUMS`. A full-50 diagnostic of published H-JEPA l2 seed42 scored **46.0 %** (23/50, mean success step 29.7; one run — evals are not run-to-run reproducible). |
| 4e | Published baseline on the replacement Cube task | **done** | Official `run_stride_eval.sbatch` `orig` rerun of unchanged published H-JEPA l2 seed42 on the 50 lift-start tasks (`cube-base-l2-s42-lift`, job 57686, 6 shards in the mesa container): **46.0 %** (23/50, mean success step 29.8, evaluation 2696 s), matching the 4d diagnostic pass task-for-task. Metrics are in `data/ckpts/cube/cube_hjepa_l2/seed42/orig/metrics.yaml`; the old pre-grasp 0.0 % result was preserved under `orig_pre_grasp_stage4a`. One run; evals are not run-to-run reproducible and the other published models/seeds have not been rerun on this task. |
| 4c | Stride-head models on the new tasks, 2 and 3 levels, seeds 42-44 | queued/configured (stop-gradient default) | Rerun l2/l3 for FourRoom, AntMaze and Cube across seeds 42-44 (18 runs) with stop-gradient heads now the default (`detach_encoder: true` in all stride configs, wrapper `DETACH=1` and `_det` names; `DETACH=0` preserves legacy joint runs). Head losses train only the head modules, so the published original-planner control should be preserved while fixed-4/fixed-8 and agreement can now be measured. Evaluate `orig` (no `+stride.*`), with Cube/AntMaze in the mesa container; FourRoom defaults to fixed8/rec/agree. |

## Not planned for now

- Choosing strides with a learned energy, or replacing the planning cost with one. Offline, a linear head
  trained with the objective of Destrade et al. (arXiv 2601.00844) on frozen latents orders states by true
  maze distance (0.95 rank agreement) where plain latent distance does not (0.5); it has not been tried in
  the planner.
- Letting the lower level run to its subgoal before replanning (the compute saving of long strides).
- One shared predictor for every stride, taking a variable-length action chunk, in place of one head per
  stride; and training agreement in as a loss (one long step should match two chained short steps).
  Candidate for after stage 1. Known so far: H-JEPA's action encoder already pools a chunk with a position
  limit and a padding mask; HWM (arXiv 2604.03208) and Hi-LeWM (2607.12547) train one high-level predictor
  on variable-length chunks, and the one comparison found is Hi-LeWM's random against fixed stride on
  Push-T (46% vs 42%, and 20% vs 20%); it moves the stride decision without removing it (horizon and
  subgoal timing are still tuned); the chained-steps loss has precedent in generative models and only
  thin, recent precedent for dynamics; an earlier variable-length predictor of ours on Cube
  (le-stride-wm) did not get planning to work.

## Log

- 2026-12-18 (stop-gradient default / Stage 4c rerun): stop-gradient heads are now the default for
  variable-stride predictors. All `*_strides.yaml` configs set `detach_encoder: true` and name runs
  `*_strides_det`; `hjepa_utils` defaults `detach_encoder` to true; `run_stride_train.sbatch` defaults
  `DETACH=1` (suffix `_det`) and `DETACH=0` explicitly restores legacy joint heads/names;
  `run_stride_eval.sbatch` follows the same naming default. This preserves the existing joint run dirs
  (`fourroom_hjepa_l{2,3}_strides/seed42-44`, Cube sweep arms). Configured the 18-run rerun matrix:
  FourRoom/AntMaze/Cube x l2/l3 x seeds 42-44 with `HUB=off`, AntMaze keeping the published 5-epoch
  25k-episode recipe; unit tests updated for the new default.
- 2026-12-18 (Stage 4d/4e): the pre-grasp Stage 4 pick-place task was a zero floor for every published
  planner tested (row 4b), so it was replaced by the lift-start carry-and-place task (row 4d). Diagnostics
  showed published H-JEPA l2 seed42 can carry and place when starting from the first lifted frame (2/2 on a
  2-task probe at offset 45 / budget 100) but fails at pre-grasp acquisition on the harder pre-grasp
  variants; changing the budget also changes the decreasing-horizon schedule. Added
  `cube_pickplace_lift_start` and the 50-task seed-42 payload
  `assets/eval_trajs/ogbench/goal_offset_45_pickplace_lift_start_val.pt` (SHA256 in
  `assets/eval_trajs/SHA256SUMS`), updated all seven Cube eval configs (`goal_offset_steps: 45`,
  `eval_budget: 100`), and verified 28 targeted unit tests plus config composition. The official `orig`
  rerun of unchanged published H-JEPA l2 seed42 (job 57686, mesa container) scored **46.0 %** (23/50, mean
  success step 29.8), matching the diagnostic pass; the old pre-grasp result is preserved under
  `data/ckpts/cube/cube_hjepa_l2/seed42/orig_pre_grasp_stage4a`. The replacement task gives detached
  stride-head training a nonzero control to preserve.
- 2026-12-18 (Stage 4b): published-model baselines on the Stage 4a pick-place task are all zero. Original planner,
  50 tasks each, 6 shards inside `jsalt.sif`: H-JEPA l2 seeds 42 / 43 / 44 = 0.0 / 0.0 / 0.0 %; H-JEPA l3 seeds
  42 / 43 / 44 = 0.0 / 0.0 / 0.0 %; H-JEPA l4 seed 42 = 0.0 %; HWM l2 seed 42 = 0.0 %; LeWM flat seed 42 = 0.0 %
  (each 0/50, written to `data/ckpts/cube/<model>/seed<seed>/orig/metrics.yaml`). A 2-task H-JEPA l2 spot check with
  `hierarchical_plan_config.level2.horizon=2` was also 0/2, so the Stage 4a horizon raise is not obviously why the
  task floor is zero. `run_stride_eval.sbatch` gained `LEVEL=flat` support (`MODEL=cube_lewm` -> `cube_flat`, orig
  only) and a graceful `config` line for published run dirs without `config.yaml`. HWM l3/l4 and remaining seeds of
  H-JEPA l4 / HWM / LeWM were not run after all completed 50-task runs were 0/50. Row 4c (detached stride heads) is
  held pending a task-difficulty decision: with a 0.0 % original-planner baseline there is no headroom to show
  whether detached heads preserve the control.
- 2026-12-18: Stage 3 Cube sweep finished (row 3a): original planner w100 2.0 / w025 2.0 / w010 12.0 vs seed-42 control
  64.0 (controls 34.0 / 40.0 at seeds 43 / 44) -> the failed gate keeps AntMaze blocked (row 3b) and joint stride heads
  through the backbone are dropped as the default. All three final checkpoints and `orig/metrics.yaml` were pushed to
  `HJEPA-adastride/checkpoints/cube_hjepa_l2_strides{,_w025,_w010}/seed42` after extending `hub.py` to upload `orig/`.
  End-of-training final probing/decoding eval crashed in all three runs (`DataLoader worker ... exited unexpectedly`
  from forked workers after CUDA init; final checkpoints were already saved, Hub upload never fired so pushes were run
  manually). Fixed in `final_probing_decoding_eval.py` by spawning workers, with picklable `ColumnTransform` z-score
  transforms and an `HDF5Dataset.__getstate__`/`__setstate__` that drops the open h5 handle; local cube-validation
  spawn smoke (2 workers, 2 batches of 128) and 14 targeted unit tests pass. No probing results exist yet for these
  runs; rerun that eval standalone once desired. Added `stride_heads.detach_encoder` (default false) to `hjepa_utils.py`,
  `models/jepa.py`, `models/hjepa.py` and the run wrapper (`DETACH=1`, suffix `_det`): head states/lower action tokens
  (and targets) are detached so only head modules learn; unit-tested on CPU, not yet GPU-smoke-tested or trained.
  Stage 4 plan written (4a-4c): longer Cube pick-and-place task from `goal_offset_steps` ~80, budget ~100-120, and a
  generator sampling mode for pre-grasp start / successful goal (the current pickup-centered mode yields <=3 candidates
  at offset 60 and none at >=70). Stage 1 FourRoom rows/seed-43 status untouched by this work.
- 2026-12-18 (later): Stage 4a done. `cube_pickplace_centered` sampling mode added and tested (unit tests; 194 candidates
  on `cube_single_expert_val`, 50 tasks seed 42 in `assets/eval_trajs/ogbench/goal_offset_80_pickplace_val.pt`; all
  goals are released successful placements within 0.025 m of target, all starts are pre-grasp and outside 0.04 m of
  goal). Cube eval configs (flat, l2/l3/l4, project variants) point at the new task with offset 80 / budget 120;
  hierarchical upper horizons raised to give l2/l3 8 and l4 16 level-1 steps of top-level lookahead. Stage 4b baselines
  are next; no Cube stride-head evaluation has been rerun on the new task yet.
- 2026-12-14: row 1c started - seeds 43 and 44 of both configs, one seed at a time so the stride experiments never
  hold more than two GPUs while other work is queued; seed 43's level-3 run is training at 32 x 4 = 128 clips/update
  on a 44 GiB card, its level-2 run is racing for one. The controls needed for the gate already exist on disk for
  these seeds: the published no-heads 2-level runs score **86.0 / 96.0 / 90.0** original at seeds 42 / 43 / 44 on the
  same 50 tasks, so each new seed gets an exact paired test rather than a comparison against a pooled mean - and
  that 10-point spread in the control alone is the clearest argument for why single-seed gaps under ~13 points were
  never going to settle anything. One harness correction worth recording: the trainer compared each run against a
  3-level "reference batch" of 32 clips/update, taken from the run sheet's *wall-clock measurement* batch rather
  than its published `loader.batch_size: 128`, and so printed `DEVIATION: 128 clips per update instead of 32` on
  every correct 3-level run. The reference is 128 at both depths; nothing in the shipped bundles was affected,
  because they read the size from `.stride_batch`, but any deviation claim sourced from a 3-level job log before
  this date should be re-checked.
- 2026-12-12: stage 1 trained and evaluated at seed 42 (2 and 3 levels, both to 7 epochs at the published 128 clips/update; no OOM and no batch-size fallback). Rows 1a/1b filled and the gate above written: the original planner is significantly below its paired no-heads control at 2 levels, fixed-8 and agreement are not. Evals used the stride eval harness (50 tasks, 6 shards); the send-back bundles include per-task chunk JSONs so the paired numbers can be recomputed independently.
- 2026-12-11 (later): the planner plans a level's strides concurrently (`stride.parallel`, same results);
  the stride configs push finished runs to `HJEPA-adastride/checkpoints` (`hub.py`). One shared predictor
  for all strides considered and deferred (see "Not planned for now").
- 2026-12-11: D1 to D3 done; plan above agreed (stage order, gate after stage 1, AntMaze and Push-T before
  Cube in stage 3, Cube task change last). Open questions for the H-JEPA authors: the paper has no stride
  ablation; stride 2 is reported, unpublished, to train better than stride 3.
