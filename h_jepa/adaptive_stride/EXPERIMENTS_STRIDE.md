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
| 1'a | FourRoom, 2 levels, seeds 42-44, batch 128 | `fourroom_hjepa_l2_strides`, `fourroom_hjepa_l2_strides_sg_jz` | done | 129/150 (86.0%) | 148/150 (98.7%) | 140/150 (93.3%) |
| 1'b | Cube, 2 levels, seeds 43 and 44, batch 128 | `cube_hjepa_l2_strides`, `cube_hjepa_l2_strides_sg_jz` | done | 18/100 (18.0%) | 20/100 (20.0%) | 20/100 (20.0%) |
| 1'b | Cube, 2 levels, seed 42, batch 16 with 8-step accumulation | `cube_hjepa_l2_strides`, `cube_hjepa_l2_strides_sg` | done | 17/50 (34.0%) | 12/50 (24.0%) | 11/50 (22.0%) |
| 1'c | FourRoom, 3 levels, seeds 43 and 44, batch 128 | `fourroom_hjepa_l3_strides`, `fourroom_hjepa_l3_strides_sg_jz` | done | 78/100 (78.0%) | 73/100 (73.0%) | 85/100 (85.0%) |
| 1'd | Cube, 3 levels, seeds 42 and 43, batch 128 | `cube_hjepa_l3_strides`, `cube_hjepa_l3_strides_sg_jz` | done | 19/100 (19.0%) | 15/100 (15.0%) | 19/100 (19.0%) |
| 1'e | AntMaze, 2 levels, seeds 42-44, batch 128 | `ant_hjepa_l2_strides`, `ant_hjepa_l2_strides_sg_jz` | done | 63/150 (42.0%) | 47/150 (31.3%) | 58/150 (38.7%) |
| 1'e | AntMaze, 3 levels, seeds 42-44, batch 128 | `ant_hjepa_l3_strides`, `ant_hjepa_l3_strides_sg_jz` | done | 99/150 (66.0%) | 70/150 (46.7%) | 89/150 (59.3%) |

Trained by Ricardo (2026-12-21 to 12-23; the batch-128 models on single H100 cards on Jean Zay), at commit
`1660c27`, and evaluated by him on 2026-12-24 with `run_stride_eval.sbatch` (50 tasks per seed, planner
seed = model seed; result folders `orig`, `fixed8`, `rec`, `agree` beside each checkpoint on the Hub).
Cube is on the lift-start task of stage 4.

Successes out of 50, per seed (original planner / fixed 8 / agreement):

| Model | Seed 42 | Seed 43 | Seed 44 |
|---|---|---|---|
| FourRoom, 2 levels | 41 / 49 / 46 | 45 / 50 / 46 | 43 / 49 / 48 |
| FourRoom, 3 levels | | 36 / 30 / 38 | 42 / 43 / 47 |
| AntMaze, 2 levels | 19 / 22 / 24 | 25 / 11 / 19 | 19 / 14 / 15 |
| AntMaze, 3 levels | 34 / 23 / 31 | 35 / 25 / 26 | 30 / 22 / 32 |
| Cube, 2 levels | 17 / 12 / 11 (small batch) | 12 / 16 / 14 | 6 / 4 / 6 |
| Cube, 3 levels | 9 / 7 / 8 | 10 / 8 / 11 | |

Tasks won and lost on the same tasks, pooled over seeds (two-sided sign test):

| Model | Fixed 8 vs original | Agreement vs fixed 8 | Agreement vs original |
|---|---|---|---|
| FourRoom, 2 levels | 21-2 (p < 0.001) | 2-10 (p = 0.04) | 14-3 (p = 0.01) |
| FourRoom, 3 levels | 12-17 | 18-6 (p = 0.02) | 16-9 |
| AntMaze, 2 levels | 19-35 (p = 0.04) | 29-18 | 23-28 |
| AntMaze, 3 levels | 21-50 (p < 0.001) | 38-19 (p = 0.02) | 23-33 |
| Cube, 2 levels, batch 128 | 15-13 | 6-6 | 14-12 |
| Cube, 2 levels, small batch | 5-10 | 5-6 | 4-10 |
| Cube, 3 levels | 12-16 | 5-1 | 16-16 |

Agreement thresholds (0.7 quantile of a 10-task record run) are 0.17 to 0.96 on FourRoom and AntMaze, about the
range seen with heads on a frozen model (D1), not the ten times smaller values of joint training. On Cube
they are uneven (level 2, stride 8: 0.01 to 0.44 across seeds).

**Gate (2026-12-25): passed on FourRoom at 2 levels and on AntMaze, not on FourRoom at 3 levels or Cube.**

- FourRoom, 2 levels: the original planner is at 86.0%, against 44% with joint training, 89.3% for plain
  H-JEPA on our evaluation and 81.3 +/- 6.7 published.
- AntMaze: 42.0% at 2 levels (39.3 published) and 66.0% at 3 levels (73.3 published).
- FourRoom, 3 levels: 78.0%, above the 69% of joint training but below 96.0 +/- 1.1 published.
- Cube: 18.0% (batch 128) and 34.0% (small batch) at 2 levels, against 46.0% for the published l2 model,
  seed 42, on the same task; 19.0% at 3 levels, with no control on that task yet. Seeds differ widely
  (6 to 17 of 50), so the head gradient is not the only cause.

**Long strides:**

- FourRoom, 2 levels: fixed 8 is clearly above the original planner, and agreement is below fixed 8.
- FourRoom, 3 levels: agreement is above fixed 8; its lead over the original planner is within noise.
- AntMaze: fixed 8 is clearly below the original planner at both depths. Agreement recovers most of the
  loss and is above fixed 8 at 3 levels, but is not above the original planner.
- Cube: the three planners are within noise of each other.

Agreement is separated from fixed 8 here for the first time. It is above the original planner only on
FourRoom at 2 levels, where fixed 8 is higher still.

### Probe: the level below as the reference for a long stride (2026-12-25, offline)

Question from Qiuyi: check a long stride at the subgoal it produces, against the level below, instead of
against a half stride that a stride like 3 does not have. Probed offline on the stage 1' models (2 levels,
three seeds each), recorded actions, about 11,000 start times per model: FourRoom validation file, AntMaze
public probing file (not the validation split of the training data). All numbers are mean squared
distance in level 2's latent space, averaged over seeds. "Level below" = the level-1 predictor rolled k
steps, then the level-2 encoder.

| Error against the true state | FourRoom | AntMaze |
|---|---|---|
| Level below, 3 steps | 0.009 | 0.063 |
| Level below, 4 steps | 0.012 | 0.097 |
| Stride-4 head, 4 steps | 0.028 | 0.098 |
| Two hops of stride 2, 4 steps | 0.026 | 0.115 |
| Level below, 8 steps | 0.023 | 0.227 |
| Stride-8 head, 8 steps | 0.066 | 0.184 |

| Rank correlation of disagreement with the stride-4 head's error | FourRoom | AntMaze |
|---|---|---|
| Against the level below | 0.76 | 0.35 |
| Against two hops of stride 2 | 0.59 | 0.26 |

| Error at step 8 when the stride is chosen by | FourRoom | AntMaze |
|---|---|---|
| Fixed 2 / fixed 4 / fixed 8 | 0.045 / 0.045 / 0.066 | 0.229 / 0.169 / 0.148 |
| Agreement, level below | 0.047 | 0.189 |
| Agreement, half stride | 0.049 | 0.187 |
| The same choices shuffled | 0.059 | 0.165 |
| Oracle | 0.033 | 0.099 |

- The level below is an accurate reference (at least as accurate as the half-stride chain everywhere, and
  better than the long heads except at 8 steps on AntMaze), and disagreement with it predicts the head's
  error a little better.
- Agreement as a selector does not lower prediction error with either reference: on FourRoom it beats the
  shuffle but not the best fixed stride; on AntMaze it is worse than the shuffle.
- Offline the long heads are the most accurate on AntMaze, where fixed 8 is the worst planner: prediction
  error under recorded actions does not explain planning success.
- The planner's disagreements (thresholds 0.3 to 0.6 on FourRoom) are about 20 times these (0.015 to
  0.05): there each stride optimises its own plan, so agreement mostly measures whether the plans differ.
- Cube: the public pickup file has 50 clips of 4 level-1 states, all immediate picks. On the two batch-128
  models the level-below error is 0.005 to 0.007 at 3 steps and does not rise at contact; the small-batch
  model predicts no better than copying. Whether agreement breaks at a grasp is not answered.

Scripts and per-model results: outside the repo (`H-JEPA-runs/probe_below/` on Qiuyi's machine).

### Stage 1'': strides 2 and 3 on every upper level (planned)

Ladder agreed 2026-12-25: every upper level offers its own stride 2 and a stride-3 head, in steps of the
level below; 4 belongs to the next level up (level 2: 2 or 3 level-1 steps; level 3: 4 or 6; level 4: 8
or 12). Stride 3 is trusted where its subgoal matches where the level below gets to in 3 steps along the
stride-2 plan. Stop-gradient on. Commands: `RUN_STRIDE_TRAINING.md`, update of 2026-12-25.

| # | Run | Output name | Status | Original planner | Fixed 3 | Agreement |
|---|---|---|---|---|---|---|
| 1''a | Fixed 4 on the stage 1' AntMaze models (2 and 3 levels) and FourRoom at 3 levels | existing `_sg_jz` | requested | | (fixed 4) | |
| 1''b | FourRoom, 2 and 3 levels | `fourroom_hjepa_l{2,3}_strides_s3_sg_jz` | requested | | | |
| 1''c | AntMaze, 2 and 3 levels | `ant_hjepa_l{2,3}_strides_s3_sg_jz` | requested | | | |
| 1''d | Cube, 2 and 3 levels | `cube_hjepa_l{2,3}_strides_s3_sg_jz` | requested | | | |

Reading: fixed 3 against the original planner says whether a slightly longer stride helps; agreement
against fixed 3 says whether choosing helps. The comparison with the 2/4/8 ladder is across different
models (stage 1'), so only a large gap is readable.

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
| 4c | Stride-head models on the new tasks, 2 and 3 levels, seeds 42-44 | queued/configured (stop-gradient) | Rerun l2/l3 for FourRoom, AntMaze and Cube across seeds 42-44 (18 runs) with Qiuyi's stop-gradient heads (`stride_heads.detach: true` in all stride configs, wrapper `DETACH=1` and `_sg` names; `DETACH=0` preserves legacy joint runs). Head losses train only the head modules, so the published original-planner control should be preserved while fixed-4/fixed-8 and agreement can now be measured. Evaluate `orig` (no `+stride.*`), with Cube/AntMaze in the mesa container; FourRoom defaults to fixed8/rec/agree. |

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
- **Stabilized 2026-12-27:** `stride_solver.py` now logs `relative_disagreement` alongside raw
  disagreement and supports `+stride.metric=relative` (raw remains the default for explicit thresholds);
  `stride_thresholds.py` defaults to the median of per-shard q0.7 quantiles, writes bootstrap/metadata
  (`thresholds.meta.json`), and selects relative automatically for new logs while remaining compatible
  with legacy raw logs; `run_stride_eval*.sbatch` defaults `rec` to 25 tasks, validates non-degenerate
  thresholds/acceptance and flags low `rec` success (`REC_MIN_SUCCESS=10`). Existing raw logs reproduce
  the robust raw thresholds offline; new `rec` runs are needed to get relative thresholds.
- **Interim reading (2026-12-27) after the stabilized rerun:** relative thresholds are stable on all
  six s3 seed42 models (meta valid, spread <= 2.9x, only cube l3 low-confidence at rec 4%), but
  agreement still does not beat the best fixed stride: fixed3 beats agree on fourroom l2 (92 vs 78),
  cube l2 (24 vs 12), ant l3 (80 vs 64); agree leads on ant l2 (54 vs 46, matching the no-heads seed42
  control 54) and slightly on fourroom l3 / cube l3. Combined with stage 1', agreement behaves as a
  recovery mechanism where a fixed long stride hurts (fourroom l3, ant l3), not a general win over the
  original planner. Offline, the level below is a better reference than half-stride chains, but
  agreement selection still does not reduce prediction error and prediction error does not explain
  planning success. Remaining confounds: single-seed s3, ~13-point single-run noise, and cross-model
  comparison with the 2/4/8 ladder. Next decisive runs: s3 seeds 43-44 and larger `rec` samples,
  especially Cube.
- **Rec50 check (2026-12-27, late):** doubling `rec` to 50 tasks on the six s3 seed42 models tightened
  per-shard threshold spread everywhere (max <= 2.81x; cube l3 L2/L3 2.90/2.43 -> 1.97/1.58) and cleared
  cube l3's low-confidence flag (rec 10%), with only modest threshold shifts (largest ant l2 1.206 ->
  1.444). `agree50` success: fourroom l2 82, l3 96, cube l2 22, l3 8, ant l2 44, l3 80 (rec25 agree was
  78/90/12/10/54/64). Versus fixed3 (92/90/24/4/46/80) agree50 wins only fourroom l3 (+6) and cube l3
  (+4), ties ant l3, and trails fourroom l2 (-10), cube l2 (-2), ant l2 (-2) — all moves within the
  ~13-point single-run noise. Larger calibration samples stabilize thresholds, not Cube planning
  success (rec50 rec 28%/10%); the earlier ant l2 agree lead over fixed3 (54 vs 46) did not survive.

## Log

- 2026-12-27: stabilized agreement calibration evaluated on all six s3 seed42 models (`rec` 25 tasks,
  `agree` 50 tasks, 6 shards, relative metric, robust per-shard median thresholds, isolated `seed42_stab`
  run dirs; jobs 62428, 62434-62438 all COMPLETED exit 0:0; smoke 62423 COMPLETED). Results (rec / agree,
  previous raw-threshold rec / agree in parentheses): fourroom l2 76 / 78 (80 / 82), fourroom l3 92 / 90
  (100 / 94), cube l2 36 / 12 (40 / 20), cube l3 4 / 10 (0 / 4, flagged low-confidence rec=4%),
  ant l2 36 / 54 (30 / 42), ant l3 68 / 64 (70 / 62). All `thresholds.meta.json` valid, metric relative,
  no spread warnings (ant l3 L3 spread improved to 2.86x from 5.46x raw); only cube l3 flagged low-confidence.
- 2026-12-27 (evening): launched larger `rec` (50 tasks) on the six s3 seed42 models in isolated
  `seed42_stab_rec50` dirs (LIS jobs 62616-62621, `rec agree`, `REC_TASKS=50`, 6 shards, relative
  metric) and JZ training for s3 seeds 43/44 (12 jobs 499402-499413, `S3=1`, 20h `qos_gpu_h100-t3`,
  same recipes as seed 42; registries updated, watcher/continuation automations active). Result: all
  rec50 jobs COMPLETED 0:0, metas valid, no low-confidence flags; rec50 agree success fourroom l2 82,
  l3 96, cube l2 22, l3 8, ant l2 44, l3 80; thresholds shifted modestly; shard spread tightened to
  <= 2.81x. Agree50 still does not consistently beat fixed3 (wins fourroom l3/cube l3, trails fourroom
  l2/cube l2/ant l2, ties ant l3).
- 2026-12-28: JZ s3 seeds 43/44 posthoc evals (part 1). 10 of 12 training runs completed (ant l3
  s43/s44 still running at 20h); 8 evals completed, ant l2 s44 eval running, ant l2 s43 transfer
  pending; all metas valid. Three-seed (s42-44) means: fourroom l2 orig 76.7 / fixed3 90.0 / rec
  78.7 / agree 84.0; fourroom l3 94.7 / 88.0 / 92.7 / 90.0; cube l2 29.3 / 20.7 / 28.0 / 14.7; cube l3
  16.7 / 7.3 / 16.0 / 10.7. Three seeds confirm fixed3 > agree on FourRoom l2 and Cube, agree only
  marginally ahead on FourRoom l3; on Cube both fixed3 and agree trail orig/rec, and Cube seed
  variance is very large (orig 8-48). Results/artifacts under seed43/seed44 dirs, pushed to HF.
  Agree improved on ant l2 (+12), ant l3 (+2), cube l3 (+6) and was slightly lower on fourroom l2 (-4),
  fourroom l3 (-4), cube l2 (-8). See `experiments/stride_training/NOTES.md` for thresholds and per-shard
  summaries. New results were kept `HUB=off` (not pushed).
- 2026-12-29: AntMaze s3 seeds 43/44 completed (jobs 63093, 63133, 63323, 63324; all thresholds meta
  valid, relative/robust, no warnings). Ant l3 s43/s44 finished training via 20h chunk continuations
  (499412/499413 + 538921/538922), transferred/pushed and evaluated. Per-seed (orig / fixed3 / rec /
  agree): ant l2 s43 38/36/30/42, s44 38/50/40/40; ant l3 s43 70/78/72/74, s44 74/70/72/66.
  Three-seed means now complete: ant l2 38.7/44.0/36.7/42.0; ant l3 72.0/76.0/74.7/73.3. Across the
  six s3 model means fixed3 is ahead of agree on 4/6 (fourroom l2 90.0 vs 84.0, cube l2 20.7 vs 14.7,
  ant l2 44.0 vs 42.0, ant l3 76.0 vs 73.3) and agree leads only marginally on fourroom l3 and cube l3;
  fixed3 beats orig on fourroom l2, ant l2 and ant l3 but trails on fourroom l3 and both Cube depths.
- 2026-12-29: DROID adaptive-stride pilot completed (frozen released H-JEPA L2 checkpoint, 256p, 16
  curated waypoint clips, 36-step open-loop trajectory-fidelity objective). Post-hoc heads stride 3/6
  trained on held-out 1000 train episodes (best cal_mse 0.09921/0.14771 at epoch 2, job 63550);
  calibration record run on 31 held-out val cal_ids gave relative robust q70 threshold 1.5653
  (acceptance 0.677, spread 1.98, no warnings, job 63580). Curated-16 clip eval (ATE xyz / Frechet
  skill mean / weighted median): JZ baseline plan_seed1 0.1584/0.3809/0.4196; native3 wrapper
  0.1718/0.3622/0.4196; fixed6 0.1656/0.3767/0.4293; agree 0.1713/0.3606/0.4330. Native3 planned
  actions match JZ baseline on 14/16 clips (<=3e-5; most <1e-6), clip 3 diverges from GPU/PyTorch
  numerical drift; excluding clip 3 all variants are within ~0.004 ATE and ~0.003 skill mean, so the
  pilot validates the pipeline and agreement selection (stride 6 on 10/16, stride 3 on 6/16) rather
  than establishing a fidelity gain. Level-2 planning time per clip: native3 13.3 s, fixed6 3.6 s,
  agree 16.9 s; level1 (~63-65 s) dominates. Details and commands in
  `experiments/droid_adaptive_stride/README.md`.
- 2026-12-29 (later): DROID data-scaling smoke 1k -> 10k training episodes on seed1 checkpoint
  (job 63846, isolated seed42_10k output). Test per-transition latent MSE on held-out 31 episodes:
  stride 3 0.06334 -> 0.03507 (-45%), stride 6 0.11075 -> 0.07015 (-37%); cal curves still improving
  at epoch 7 (cal_mse 0.0669/0.1150 vs 0.0992/0.1477 at 1k), no overfit yet. Recalibrated agreement
  threshold 1.6316 (median rel disagreement 1.040, acceptance 0.710, spread 2.32, no warnings, job
  63849). Curated-16 eval: fixed6 ATE 0.1551 m / skill mean 0.4295 / weighted median 0.4433 (1k:
  0.1656/0.3767/0.4293); agree 0.1645/0.3883/0.4196 (1k: 0.1713/0.3606/0.4330), choosing stride 6 on
  11/16 clips. Excluding unstable clip 3: native3 0.1658/0.3836, 1k fixed6 0.1696/0.3808, 10k fixed6
  0.1643/0.4188, 10k agree 0.1579/0.4114 (ATE/skill mean). Data scaling yields a stable-clip fidelity
  gain; agree still trails fixed6, and 10k heads are underfit at 7 epochs.
- 2026-12-30: DROID 10k 30-epoch continuation on Jean Zay A100 (job 622518, output
  `seed42_10k_e30/`, cross-run cache reuse from the LIS 10k cache, commit 0662b78). Best cal_mse
  improved (stride 3 0.06164/epoch16, stride 6 0.10969/epoch24) but held-out test MSE regressed
  slightly (stride 3 0.03507 -> 0.03706, stride 6 0.07015 -> 0.07316). Follow-up calibration/eval job
  64136: robust rel q70 threshold 1.8013 (acceptance 0.645, spread 2.505, no warnings); curated-16
  fixed6 ATE/skill mean/weighted median 0.1948/0.4249/0.4849 (epoch7 0.1551/0.4295/0.4433), agree
  0.2039/0.3842/0.4138 (epoch7 0.1645/0.3883/0.4196), agree selecting stride 6 on 12/16 (stride 3 on
  ep 1,3,8,11). More epochs do not improve trajectory fidelity; epoch-7 10k heads remain preferred.
- 2026-12-31: DROID clean split, regularization/early-stop sweep, 25k diverse data, and expanded
  heldout31 multi-seed eval. Found old 10k train included 8 val episodes (4 heldout31 test episodes;
  curated16 unaffected). Added `--exclude-val-from-train` (3941a45) and refreshed clean caches:
  clean10k (job 64694, `seed42_10k_clean/`), clean25k (job 64695, `seed42_25k_clean/`), reg variants
  (jobs 64696–64700, clean10k cache). Held-out 31 test MSE: clean10k 0.03407/0.06711 (old leaky
  0.03507/0.07015); wd 0.01 unchanged, wd 0.1 0.03411/0.06721, dropout 0.1 0.04899/0.08196, early-stop
  es30 (stopped ep15/ep12, best cal 0.06297/0.11128) 0.03411/0.06665; clean25k 0.03070/0.05803
  (paired deltas -0.00337+/-0.00036 and -0.00909+/-0.00092). Regularization/early stopping do not
  help; 25k diverse data is a clear offline win.
  Expanded heldout31 manifest (31 clips, built from val test_ids) evaluated over planner seeds 1–3
  (`droid_expanded_cal.sbatch`, `droid_expanded_eval.sbatch`, `summarize_expanded_eval.py`, a3292ba).
  Robust relative q70 thresholds clean10k 1.0593 (acceptance 0.613), clean25k 2.2155 (0.645), no
  warnings. Heldout31 ATE/skill mean/weighted median (mean+/-std across 3 seeds): clean10k fixed6
  0.1347+/-0.0060 / 0.3993+/-0.0074 / 0.4913+/-0.0258; clean10k agree 0.1375+/-0.0017 / 0.3714+/-0.0076
  / 0.4908+/-0.0241; clean25k fixed6 0.1334+/-0.0040 / 0.4071+/-0.0114 / 0.4924+/-0.0266; clean25k agree
  0.1377+/-0.0019 / 0.3794+/-0.0093 / 0.4601+/-0.0315. Curated16 seed1 continuity: clean10k fixed6
  0.1904/0.4106/0.4494, agree 0.1875/0.3930/0.4176; clean25k fixed6 0.1634/0.4202/0.4474, agree
  0.1564/0.4340/0.4792 (old10k reference 0.1551/0.4295/0.4433 and 0.1645/0.3883/0.4196). Planner-seed
  std small; 25k gives modest heldout31 skill gain (+0.008, paired +/-0.009) after large offline gain;
  fixed6 still beats agree by ~0.028 mean skill on heldout31. All 1k/10k/e30 artifacts preserved.
- 2026-12-25 (later): offline probe of the level below as agreement reference (stage 1', "Probe"). Stride
  heads can now train at strides off the level's steps (3), and the agreement planner compares such a
  stride with the level below; the stride configs round the clip length up. Next batch for Ricardo: fixed
  4 on the stage 1' models and the 2-or-3 ladder (stage 1'').
- 2026-12-25: Ricardo's planning evaluations of 16 stop-gradient models recorded (stage 1'). The original
  planner is back at the plain model's level on FourRoom at 2 levels and on AntMaze, not on FourRoom at 3
  levels or Cube. Fixed 8 helps on FourRoom at 2 levels and hurts on AntMaze; agreement is separated from
  fixed 8 for the first time.
- 2026-12-23 (later): fixed 8 and agreement on AntMaze added to the evaluation list, without a smoke on
  our side; the planner has not run there before.
- 2026-12-23: 17 stop-gradient models on the Hub (FourRoom, Cube, AntMaze; 2 and 3 levels), none evaluated
  in planning. An ordered evaluation list added to the run sheet, run with `run_stride_eval.sbatch` (a
  script of ours for the same job was added and removed the same day).
- 2026-12-19: seeds 43 and 44 of stage 1 and the Cube head-weight sweep recorded; stage 1 gate failed.
  Stop-gradient on the heads added (`stride_heads.detach`, on in the `*_strides` configs); stage 1'
  defined. Lowering the head weight on Cube (1.0, 0.25, 0.1) did not recover the model.
- 2026-12-19: integrated Qiuyi's pushed commit `98f63d1` (`stride_heads.detach` / `StridePredictor.detach_inputs`,
  `_sg` rerun names) with the local AntMaze configs and Stage 4 Cube work. The wrapper/eval harness follow the
  canonical `detach` key and `_sg` suffix; `hjepa_utils` validates `detach` and defaults it to false only for
  configs/checkpoints that do not set it. Configured the 18-run rerun matrix: FourRoom/AntMaze/Cube x l2/l3 x
  seeds 42-44 with `HUB=off`, AntMaze keeping the published 5-epoch 25k-episode recipe.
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
  runs; rerun that eval standalone once desired. Added `stride_heads.detach` (default false) to `hjepa_utils.py`,
  `models/jepa.py`, `models/hjepa.py` and the run wrapper (`DETACH=1`, suffix `_sg`): head states/lower action tokens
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
- 2026-12-15 (evening): longer FourRoom routes scoped and dropped (the maze caps routes near 125 steps).
- 2026-12-15 (later): arrival-time table added (`success_by_budget.py`); harder FourRoom task sets (longer
  routes, closed doors) to be generated with `scripts/generate_fourroom_eval_tasks.py` and evaluated.
- 2026-12-15: seed 42 of 1a and 1b in from Ricardo (results above). Gate revised: compare the new models
  with the agreement planner against H-JEPA as published, not the original planner on the new models.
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
