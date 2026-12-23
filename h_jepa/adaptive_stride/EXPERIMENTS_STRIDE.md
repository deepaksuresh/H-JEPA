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

## Reading results by arrival time

The 50 published FourRoom tasks are all the same shape: a 76-step expert route with two room crossings
(36 of the 50 have one door closed), and a budget of 210 steps. Successful runs take 170 to 190 steps, so success at the full
budget mostly records whether the agent arrived in the last fifth of it, and failures are spread over all
tasks (in 15 runs no task failed in half of them). The stride-2 planner's lookahead at 2 levels (24 level-1
steps, 120 environment steps) already covers the route. Re-cutting the same runs at tighter budgets
(`python adaptive_stride/success_by_budget.py LABEL=RUN/metrics.yaml ...`) separates what ties at 210:

| Success within | 140 | 160 | 180 | 210 | Tasks | Median steps |
|---|---|---|---|---|---|---|
| Plain 2-level, original planner (seeds 42-44) | 3% | 23% | 72% | 89% | 150 | 171 |
| Plain 2-level, agreement | 1% | 18% | 58% | 93% | 150 | 178 |
| Plain 2-level, fixed 8 | 1% | 7% | 60% | 92% | 150 | 178 |
| Stride model 2-level, original (seed 42) | 4% | 6% | 20% | 52% | 50 | 187 |
| Stride model 2-level, agreement | 4% | 10% | 18% | 80% | 50 | 190 |
| Stride model 2-level, fixed 8 | 4% | 6% | 20% | 82% | 50 | 192 |
| Stride model 3-level, original (seed 42) | 12% | 26% | 44% | 78% | 50 | 175 |
| Stride model 3-level, agreement | 6% | 14% | 44% | 86% | 50 | 179 |
| Stride model 3-level, fixed 8 | 2% | 4% | 24% | 80% | 50 | 188 |

Reading (no significance tests run on these cuts): on the plain models the original planner arrives
sooner than the long-stride planners, which the full budget hides; the models trained with stride heads
arrive later than the plain ones under every planner. Report this table with every new result.

### Longer FourRoom routes: not possible, skipped (2026-12-15)

The maze caps route length. With the repo's task generator (60 expert routes per setting): two room
crossings give 42 to 96 steps (median 65), three crossings with a closed door give 74 to 125 (median 92).
`--cross-n-rooms 2 --max-steps 110` and `--cross-n-rooms 3 --max-steps 150` accept nothing;
`--cross-n-rooms 3 --max-steps 110` works. The longest route is about what the stride-2 planner already
sees at 2 levels (120 steps), so FourRoom cannot test reach beyond the lookahead. Decision: no
longer-route task sets here; use the arrival-time table on the published tasks, and test reach in a
larger environment (AntMaze, stage 3). Not tried: giving both planners fewer planning hops.

## Planned

Status: `todo`, `running`, `done`, `dropped`. Each stage starts only if the gate before it passes.

### Stage 1: FourRoom, 2 and 3 levels (the gate for everything after)

| # | Run | Config | Status | Original planner | Fixed 8 | Agreement | Notes |
|---|---|---|---|---|---|---|---|
| 1a | 2 levels, heads 4 and 8 on level 2, seed 42 | `fourroom_hjepa_l2_strides` | done | 52% (26/50) | 82% (41/50) | 80% (40/50) | control: 84 / 90 / 92 (seed 42), 89.3 / 92.0 / 92.7 (three seeds) |
| 1b | 3 levels, heads 4 and 8 on levels 2 and 3, seed 42 | `fourroom_hjepa_l3_strides` | done | 78% (39/50) | 80% (40/50) | 86% (43/50) | control: 96.0 +/- 1.1 published (original planner) |
| 1c | Seeds 43 and 44 of 1a | `fourroom_hjepa_l2_strides` | done | 44% (22/50), 36% (18/50) | 56% (28/50), 54% (27/50) | 50% (25/50), 64% (32/50) | |
| 1d | Seeds 43 and 44 of 1b | `fourroom_hjepa_l3_strides` | done; seed 44 original planner not uploaded | 60% (30/50), - | 70% (35/50), 68% (34/50) | 76% (38/50), 66% (33/50) | |

What it can show: whether training with the heads harms the model (original planner clearly below its
control), and whether heads trained with the model plan better than ones added afterwards.

Seed 42 results (Ricardo, 2026-12-12 to 12-14; files in `HJEPA-adastride/checkpoints`, heads from the
model itself, same planner settings in every arm):

- Trained at batch 16 with 8-step accumulation (2 levels) and batch 32 with 4-step (3 levels) on a 44 GB
  card, 7 epochs; not the published batch of 128 in one step.
- The original planner is clearly worse on these models: 32 points below its control at 2 levels, 18
  below the published figure at 3. Whether the heads or the small batch cause it is not separated (no
  plain model was trained the same way).
- The long-stride planners are not: at 2 levels, agreement beats the original planner on 16 tasks and
  loses on 2, fixed 8 on 16 and 1; agreement against fixed 8 is 3 to 4. At 3 levels the arms are within
  noise (agreement against original 9 to 5, against fixed 8 4 to 1).
- Against H-JEPA as published (plain model, original planner): 80% against 84% at 2 levels (same-machine
  control), 86% against 96% at 3 levels (published control only). Parity within the 13-point bar on one
  seed; the 3-level row is the weaker one.
- Agreement chose stride 8 on 46% of level-2 calls at 2 levels; at 3 levels on 64% of level-2 and 37% of
  level-3 calls.
- Thresholds came out about ten times smaller than with heads trained afterwards (0.03 and 0.07 at 2
  levels, against 0.47 and 0.72), so a fixed threshold does not transfer across training regimes.

Three seeds (seeds 43 and 44 in 2026-12-16 and 12-17; same batch settings):

| Model | Original planner | Fixed 8 | Agreement | Control (plain model, original planner) |
|---|---|---|---|---|
| 2 levels, 150 tasks | 44% (66) | 64% (96) | 65% (97) | 89.3% same machine; 81.3 +/- 6.7 published |
| 3 levels, 150 tasks (original: 100) | 69% (69/100) | 73% (109) | 76% (114) | 96.0 +/- 1.1 published |

- 2 levels, paired over 150 tasks: agreement beats the original planner on 39 tasks and loses on 8;
  agreement against fixed 8 is 13 to 12.
- Seeds 43 and 44 are well below seed 42 in every arm, so the seed-42 reading (parity within noise) does
  not hold: with any planner, the models trained with the heads are below H-JEPA as published.
- Agreement and fixed 8 remain indistinguishable.

**Gate result (2026-12-19): failed.** Models whose heads train the encoders plan worse than H-JEPA, with
the original planner and with the long-stride planners. Cube shows the same (stage 3, row 3c). Decision:
stride heads no longer send gradient into the rest of the model (`stride_heads.detach: true`, stage 1').
Not separated: the small batch (16 with 8-step accumulation), which the stage 1' runs also test.

**Gate as revised 2026-12-15 (superseded by the result above):** the models are trained differently from the original, so the test is no
longer the original planner on the new models but the new models with the agreement planner against
H-JEPA as published. On seed 42 that holds within noise; seeds 43 and 44 decide.

**Original gate (superseded):** the original planner on the new models is not clearly below its control
(not 13 or more points below on a single seed; not significantly below on three). If it is, stop and
revisit the head loss weight (`stride_heads.weight`, untuned at 1.0) before any further training.

### Stage 1': the same with a stop-gradient on the heads (`stride_heads.detach: true`)

The heads read the level's states and the lower level's action embeddings detached, so the encoders and
each level's own predictor train as in plain H-JEPA; only the heads' own action encoder and predictor
learn from the head losses. This is the setting of D1 (heads on a frozen model), trained in one run.

| # | Run | Config, output name | Status | Original planner | Fixed 8 | Agreement |
|---|---|---|---|---|---|---|
| 1'a | FourRoom, 2 levels, seeds 42-44, batch 128 | `fourroom_hjepa_l2_strides`, `fourroom_hjepa_l2_strides_sg_jz` | trained; evaluation pending | | | |
| 1'b | Cube, 2 levels, seeds 43 and 44 at batch 128, seed 42 at batch 16 with 8-step accumulation | `cube_hjepa_l2_strides`, `cube_hjepa_l2_strides_sg_jz` and `cube_hjepa_l2_strides_sg` | trained; evaluation pending | | not possible on the published task | not possible |
| 1'c | FourRoom, 3 levels, seeds 43 and 44, batch 128 | `fourroom_hjepa_l3_strides`, `fourroom_hjepa_l3_strides_sg_jz` | trained; evaluation pending | | | |
| 1'd | Cube, 3 levels, seeds 42 and 43 at batch 128, seed 44 at batch 32 with 4-step accumulation | `cube_hjepa_l3_strides`, `cube_hjepa_l3_strides_sg_jz` and `cube_hjepa_l3_strides_sg` | trained; evaluation pending | | not possible | not possible |
| 1'e | AntMaze, 2 and 3 levels, seeds 42-44, batch 128 | configs not on the remote, `ant_hjepa_l2_strides_sg_jz` and `ant_hjepa_l3_strides_sg_jz` | trained; evaluation pending | | not run there yet | not run there yet |

Trained by Ricardo (2026-12-21 to 12-23; the batch-128 models on single H100 cards on Jean Zay), at commit
`1660c27`, which is not on the remote. What to evaluate, in order, and the one command per model
(`eval_stride_model.sh`): `RUN_STRIDE_TRAINING.md`, update of 2026-12-23.

**Gate:** the original planner is back within noise of plain H-JEPA (FourRoom 2 levels: 89.3% same
machine, 81.3 +/- 6.7 published; 3 levels: 96.0; Cube: 47.3 +/- 2.7), and agreement is not below it. If the
original planner is still low at the same batch settings, the batch is the cause and the next run is at
128 clips per step (run sheet, "Batch size and memory", option 1).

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
| 3c | Cube, 2 levels, existing data and task | `cube_hjepa_l2_strides` | done with heads training the encoders (seed 42, batch 16 with 8-step accumulation, 8 epochs); to repeat as 1'b | original planner: 2% (1/50) at head weight 1.0, 2% (1/50) at 0.25, 12% (6/50) at 0.1 | published: 47.3 +/- 2.7. The published task is 4 level-1 steps long, so only the original planner can be evaluated: this run tests harm, not long strides |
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

## Open question: the agreement thresholds

A stride fails when its plan lands further from its half-stride plan than a threshold: the 0.7 quantile of
the disagreements logged in a recording run, per model, level and stride. To decide as more environments
are added:

- **Does a fixed threshold transfer?** On the three 2-level FourRoom seeds, the 0.7 quantile over the full
  50-task agreement runs is 0.47, 0.48, 0.47 for stride 4 and 0.76, 0.67, 0.74 for stride 8; the largest
  disagreements are about 2, roughly the distance between two unrelated latent states. So the measure
  seems to sit on a common scale across models. Whether the same numbers hold on Cube is unknown; the
  first Cube recording run will show it. If they do, per-environment calibration can go.
- **Calibration was noisier than the models.** The thresholds actually used came from 10 tasks per seed:
  0.36, 0.62, 0.67 for stride 4 and 0.66, 0.74, 0.74 for stride 8. Record on more tasks, or pool seeds.
- **Is the threshold meaningful?** The 0.7 was fixed in advance and never tuned against outcomes. It is
  reproducible; it has not been shown that strides failing it would have planned worse.
- **Relative disagreement** (divide by how far the plan moves from the current state, for a unitless
  threshold) is an option if the raw scale does not transfer. It cannot be scored from the current logs,
  which do not record plan movement.

## Log

- 2026-12-23: 17 stop-gradient models on the Hub (FourRoom, Cube, AntMaze; 2 and 3 levels), none evaluated
  in planning. `eval_stride_model.sh` and an ordered evaluation list added to the run sheet.
- 2026-12-19: seeds 43 and 44 of stage 1 and the Cube head-weight sweep recorded; stage 1 gate failed.
  Stop-gradient on the heads added (`stride_heads.detach`, on in the five `*_strides` configs); stage 1'
  defined. Lowering the head weight on Cube (1.0, 0.25, 0.1) did not recover the model.
- 2026-12-15 (evening): longer FourRoom routes scoped and dropped (the maze caps routes near 125 steps).
- 2026-12-15 (later): arrival-time table added (`success_by_budget.py`); harder FourRoom task sets (longer
  routes, closed doors) to be generated with `scripts/generate_fourroom_eval_tasks.py` and evaluated.
- 2026-12-15: seed 42 of 1a and 1b in from Ricardo (results above). Gate revised: compare the new models
  with the agreement planner against H-JEPA as published, not the original planner on the new models.
- 2026-12-12 (later): open question on the agreement thresholds recorded above.
- 2026-12-12: agreement mode plans a shorter stride only when the longer ones disagree (`stride.lazy`, same
  choice). Agreed order for Cube: after the stage 1 gate, train Cube 2 and 3 levels and evaluate both the
  original planner and the agreement planner on the published task (parity; the task only leaves room for
  strides 2 and 4), before the task is changed. Owed first: Cube smokes of training and of the planner.
- 2026-12-11 (later): the planner plans a level's strides concurrently (`stride.parallel`, same results);
  the stride configs push finished runs to `HJEPA-adastride/checkpoints` (`hub.py`). One shared predictor
  for all strides considered and deferred (see "Not planned for now").
- 2026-12-11: D1 to D3 done; plan above agreed (stage order, gate after stage 1, AntMaze and Push-T before
  Cube in stage 3, Cube task change last). Open questions for the H-JEPA authors: the paper has no stride
  ablation; stride 2 is reported, unpublished, to train better than stride 3.
