# Experiment 3 — Self-supervised rollout-aware adaptive stride selection

## Goal and design

The oracle results support the value of temporal placement, but Experiment 2's learned local-error estimator rarely beats a schedule obtained by shuffling its own strides. Test whether a lightweight selector trained on **common-endpoint rollout consequences** learns more useful temporal decisions, improves terminal prediction accuracy and/or reduces prediction-stage latency. This is the final planned frozen-representation experiment before jointly training an adaptive H-JEPA; it is not a full planning experiment.

Reuse Experiment 1's frozen backbone, four independently trained L2 predictors (strides 1, 2, 4, 8), cached state/action embeddings and optional position probe. Reuse Experiment 2's saved local selector as a head-to-head baseline and one of the training-state generation policies. No predictor/backbone retraining. No RL, reward labels, human annotations or environment interaction. All supervision is derived from recorded observations/actions and model predictions.

At a training state, branch on each feasible first stride and complete the window to the **same endpoint** using each of three fixed-cap continuation policies (caps 2, 4, 8, choosing the largest feasible stride at most the cap). Start from actual or autoregressively predicted embeddings, collect states under fixed, random, old learned (alpha=.5), and teacher-reset schedules. Teacher reset is only a source of training states; candidate continuations always propagate predictions. By default collect one window per training episode/horizon and label every second decision including the first. Batching avoids exhaustive schedule search; label generation is still more expensive than Experiment 2. No test data is used for training labels.

For each candidate first stride `k`, form an approximate cost target:

```
J(k, lambda) = min over continuation caps c [terminal_MSE(k,c)/s + lambda * hops(k,c)]
regret(k, lambda) = J(k, lambda) - min over feasible k' J(k', lambda)
```

`s` is the mean finite feasible terminal MSE over training labels; `lambda` is a dimensionless per-hop penalty (the equivalent raw-MSE penalty is `s*lambda`). The minimum uses hindsight only when making training labels, and is optimistic over this restricted continuation family. These are not exact optimal cost-to-go targets, nor necessarily costs under the eventual learned continuation policy. The selector learns relative regrets with masked Huber loss plus a gap-weighted pairwise ranking term, sampled across a fixed lambda grid. The selector receives the current L2 state, the known candidate action suffix through the window endpoint (project each action to 8 dimensions, preserve ordering and mask padding), remaining horizon, and lambda. Width 64, dropout .1, weight decay .01; 36,996 parameters for the actual 192-dimensional state/action embeddings and max horizon 32 (previous selector 239,620). Store collected actions in float16 to reduce host memory; cast back to float32 for training. Model selection uses actual autoregressive validation rollout objective across three prespecified lambda values rather than regression loss alone. Validation includes a train-mean constant regret comparator (diagnostic, not a strong deployable baseline).

At inference, choose the feasible stride with minimum estimated regret, then execute **only that predictor**, propagate its prediction, and repeat. No target embeddings, branch search or additional predictor executions during learned inference. Ties favor longer strides. `lambda=inf` explicitly executes longest feasible strides without selector computation: this is a fixed-stride fallback, not learned adaptivity. Selector is small, but its latency must be measured rather than assumed from parameter count.

## Install

From the H-JEPA fork root, branch `adaptive-h-jepa`, unzip `adaptive_hjepa_experiment3.zip`. It adds `h_jepa/adaptive_stride/rollout_aware.py`, `test_rollout_aware.py`, and this README. Requires Experiment 1 `run.py`, `core.py` and Experiment 2 `learned.py` (unchanged), and the same native H-JEPA environment as earlier experiments. Only load trusted local artifacts; original native configuration resolver and full-object backbone checkpoint loading may execute code.

## Run

From `H-JEPA/h_jepa` in the existing H-JEPA environment:

```bash
export HJEPA_HOME=/your/actual/data/path
SRC="$HJEPA_HOME/experiments/adaptive_stride/fourroom/seed42"
LOCAL="$HJEPA_HOME/experiments/adaptive_stride_learned/fourroom/seed42"
BASE="$HJEPA_HOME/experiments/adaptive_stride_rollout/fourroom"
```

`SRC` must contain Experiment 1 `config.json`, `cache/embeddings.pt`, `checkpoints/predictor_k{1,2,4,8}.pt`, `results/thresholds.json` and optionally `checkpoints/position_probe.pt`. `LOCAL` must contain Experiment 2 `config.json` and `selector.pt`. The program verifies matching prior metadata, cache and predictor hashes, and local selector hash. The original native config.yaml is required (recorded location by default; use `--config` if relocated). Fresh or reused Experiment 2 test extraction additionally requires the original backbone object checkpoint and normalizer, verified by hash; use `--checkpoint` if relocated. `--val-file` relocates the original validation HDF5 (original file size checked; operator must verify identical content). Use new/empty output directories, never overwrite earlier experiments.

### 1. Smoke (explicitly exploratory, cached Experiment 1 test; no backbone extraction)

```bash
python adaptive_stride/rollout_aware.py \
  --source "$SRC" --local-source "$LOCAL" --out "$BASE/smoke42" \
  --reuse-old-test --train-episodes 8 --selector-val-episodes 4 \
  --cal-episodes 4 --test-episodes 4 --epochs 1 --horizons 8 \
  --train-windows 1 --eval-windows 1 --collect-batch 8 --batch-size 16 \
  --lambdas 0 0.1 1 --random-reps 1 --mix-reps 1
```

### 2. Fresh-data preflight

```bash
python adaptive_stride/rollout_aware.py \
  --source "$SRC" --local-source "$LOCAL" --out "$BASE/seed42" \
  --preflight-only
```

The default pilot needs 50 eligible unused official-validation episodes, excluding the original Experiment 1 calibration/test IDs and Experiment 2 test IDs. The supplied previous results show that those sets together cover IDs **0–149**, and all three seeds used the same Experiment 2 test IDs. The original validation file may have no further eligible episodes; its full episode count is not available from the shared result archives. Preflight checks the actual HDF5 before expensive training and creates no output. For an independent file, append `--new-test-file /path/fresh_fourroom.h5` to preflight and pilot; the operator must verify no overlap with all prior trajectories and that the format matches. If prior test IDs differ across seeds or additional prior studies used the same file, pass their configs using `--exclude-test-config path1/config.json path2/config.json`. Fresh here means unseen by these adaptive experiments; the original backbone may have used the official validation file.

### 3. Full pilot (fresh default)

```bash
python adaptive_stride/rollout_aware.py \
  --source "$SRC" --local-source "$LOCAL" --out "$BASE/seed42" \
  --epochs 12 --horizons 8 16 32
```

If preflight reports no fresh episodes and an independent HDF5 is not immediately available, **do not block progress**: explicitly run the following exploratory comparison against the same Experiment 2 test episodes/windows instead. Keep it separate from a future confirmatory run.

```bash
python adaptive_stride/rollout_aware.py \
  --source "$SRC" --local-source "$LOCAL" --out "$BASE/seed42_exploratory" \
  --reuse-exp2-test --epochs 12 --horizons 8 16 32
```

This re-extracts Experiment 2 test embeddings from the original validation HDF5 (needs original checkpoint and normalizer); with unchanged default horizons/window count/split seed it reproduces the Experiment 2 test window selection. It is useful for development, not independent confirmation. The original cached test mode is intended for smoke/debugging. No silent fallbacks. If GPU memory is insufficient, reduce `--collect-batch 16` (batching of label generation/calibration; no change to continuation family). If compute is limited, an initial smaller pilot may use `--train-episodes 250 --label-every 3 --epochs 6`; record settings and do not present as the full run. Repeat for seeds 43/44 using their corresponding `SRC`, `LOCAL`, and separate output dirs. The seed defaults to the original predictor seed; split seed defaults to 2026. GPU is recommended for native runs.

## Evaluation and expected outcomes

- Same frozen heads and original selector training/validation episode partition as Experiment 2. New selector validation and calibration are separate. Calibration sweeps lambda, original epsilon thresholds and the previous alpha grid on autoregressive calibration rollouts, not test data. Pick best calibration terminal MSE under nominal H/2, H/4, H/8 mean selected-hop limits; freeze all choices in `operating_points.json` before reading fresh test observations. Report actual achieved test hops and latency; nominal budgets need not equal achieved budgets. Calibration is batched; timing is serial and synchronized.
- Compare fixed 1/2/4/8, threshold oracle, power oracle, Experiment 2 learned local selector (`learned`), new rollout-aware selector (`rollout_aware`), and a strong **state-independent mixed schedule** (`mixed`). The mixed library includes candidates at every feasible hop count from H/8 to H, generated by dyadic splits with random/ascending/descending order; the best calibration schedule within each budget is frozen and applied identically to all test windows. This is a finite schedule search, not globally optimal. It is a deployable baseline that does not inherit test-specific stride counts. Every adaptive method gets a per-window matched-random control preserving its exact stride multiset; randomized controls are precomputed and are not independently deployable selectors.
- Primary scientific test: lower terminal MSE than the new selector's matched random at identical stride composition; compare also against the state-independent mixed baseline and old selector. Examine H=16/32 first (where oracle gains were strongest), but report H=8 and all budgets including degenerate schedules. `paired_random.csv` and `paired_baselines.csv` give episode-cluster bootstrap intervals (5,000 resamples, unadjusted; treat as exploratory, not independent tests across shared episodes/seeds). The latter compares methods at the same nominal budget, **not necessarily matched actual latency or calls**. Check both Pareto plots before claiming improved trade-offs. Avoid test-set operating point tuning.
- Measure terminal L2 MSE, optional position error, selected hops, actual predictor executions, selector executions, synchronized single-window rollout latency, stride counts and temporal coverage. Latency includes the selector and predictor dispatch but excludes raw observation/action encoding, transfers, target scoring, planning and environment interaction. Oracle hop cost is counterfactual; oracle latency is not a deployable comparison. The latency plot includes only independently executable fixed, mixed and learned policies.
- Expected positive result: rollout-aware policy beats local error selection and matched random more consistently, improves the accuracy–actual-latency frontier over fixed and mixed schedules, and validation regret beats the constant diagnostic. Not guaranteed. If it only improves fixed comparisons but not mixed/random, we have improved the stride mixture rather than demonstrated better placement. If it fails, the targets may be noisy or the frozen representations may lack relevant information; do not conclude adaptive H-JEPA is impossible. Move toward jointly learned representations and duration-conditioned predictions rather than repeatedly tuning frozen selectors.

## Output structure

Same per-seed layout as Experiment 2, under `experiments/adaptive_stride_rollout/fourroom/seed42/` (or `seed42_exploratory/`):

```
config.json                # provenance, hashes, split IDs, test status, label counts
selector.pt                # best validation-rollout checkpoint
selector_training.csv      # training/validation losses, actual validation rollout cost
selector_validation.csv    # regret / optimal-choice rate vs training-mean baseline
calibration.csv            # full sweep, including mixed schedules
operating_points.json      # frozen choices
test_rollouts.csv         # raw per-window errors, actual calls, timing, stride sequence
summary.csv                # aggregated by method/horizon/budget
paired_random.csv          # exact matched-random comparisons and CIs
paired_baselines.csv       # paired comparison against old learned / mixed
stride_distribution.csv    # per-stride mean count and hop/temporal fraction
hops.png
mean_rollout_ms.png
selector_loss.png
paired_random.png
stride_distribution.png
report.html                # standalone embedded plots and summary tables
```

Share whole per-seed output directories (small selector weights included if desired), logs and any independent data provenance, but never commit generated results, checkpoints or datasets to Git. `config.json` contains the code hash and frozen operating-point hash; keep the actual source commit ID with cluster job logs. Use `--preflight-only` to inspect split eligibility without creating results.

## Tests and verification

```bash
cd adaptive_stride
OMP_NUM_THREADS=1 python -m unittest -v test_core test_learned test_rollout_aware
```

17 combined automated tests passed in the development container (8 new tests), including common-endpoint branches against explicit serial schedules, masked choices, ranking/regret targets, exactly one selected head per hop, batch/serial agreement, deterministic mixed schedule library, synthetic end-to-end report generation, and a mocked native-factory CLI integration test for fresh test exclusion and freeze-before-extraction. Real seed42 cache metadata, hashes, previous selector load and state/action dimensions were verified from the shared archives. Actual native H-JEPA model factory, GPU label collection and performance remain untested here; run the real smoke first. There are no real Experiment 3 numerical results yet.
