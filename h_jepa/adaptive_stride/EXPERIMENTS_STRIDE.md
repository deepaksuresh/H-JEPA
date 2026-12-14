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

### Stage 2: FourRoom, 4 levels

| # | Run | Config | Status | Original planner | Fixed 8 | Agreement | Notes |
|---|---|---|---|---|---|---|---|
| 2a | 4 levels, heads 4 and 8 on levels 2 and 3, 4 on level 4, seed 42 | `fourroom_hjepa_l4_strides` | todo | | | | control: 80.0 +/- 4.0 published; stride 8 does not fit an episode at level 4 |

Low priority: the published 4-level model is below the 3-level one in every environment.

### Stage 3: the other environments, all depths

Order: AntMaze and Push-T first, since their published tasks are long enough for the planner to use
strides of 4 and 8 (18- and 16-step upper lookaheads); then Cube.

| # | Run | Config | Status | Result | Notes |
|---|---|---|---|---|---|
| 3a | AntMaze, 2 / 3 / 4 levels | to write | todo | | published: 39.3 / 73.3 / 63.3; level 1 uses proprio (accepted by the head checks) |
| 3b | Push-T, 2 / 3 / 4 levels | to write | todo | | published: 45.3 / 17.3 / 0.7 |
| 3c | Cube, 2 levels, existing data and task | `cube_hjepa_l2_strides` | todo | | published: 47.3 +/- 2.7. The published task is 4 level-1 steps long, so only the original planner can be evaluated: this run tests harm, not long strides |
| 3d | Cube, 3 levels | `cube_hjepa_l3_strides` | todo | | after 3c and after the task is changed (stage 4) |

Before any stage-3 run: write the missing configs (which strides fit depends on each dataset's episode
length), smoke-test each config on that environment's real data on a GPU (memory differs per
environment), and train Experiment 1 predictors or use the checkpoint's own heads for the planner.

### Stage 4: Cube with real pick-and-place tasks

| # | Work | Status | Notes |
|---|---|---|---|
| 4a | Replace the published Cube task (short windows centred on the grasp) with longer pick-and-place tasks | todo | needed before long strides can be evaluated on Cube at all |
| 4b | Baselines of the published models on the new tasks | todo | |
| 4c | Models with stride heads on the new tasks, 2 and 3 levels | todo | |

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
