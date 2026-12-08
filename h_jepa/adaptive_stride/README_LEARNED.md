# Experiment 2 — Learned adaptive temporal stride selection

**Goal:** recover the oracle's long-horizon prediction benefit without future target embeddings, and measure actual inference cost. This is a bridge to jointly trained adaptive H-JEPA, not the final architecture.

## Design

Reuse the four trained L2 heads (`k=1,2,4,8`), frozen L1/L2 state encoders, cached L1 action embeddings and optional position probe from Experiment 1. No backbone or predictor retraining. Add one small two-hidden-layer MLP (width 128). It receives the current L2 state, the next up-to-eight known L1 action embeddings (padded and masked near the horizon), and produces four positive error estimates in one pass. It never calls the four predictors to select a stride. The selected predictor alone executes:

`k = argmin_k estimated_error(k) / k**alpha`, masking infeasible durations. Ties favor longer strides. `alpha=inf` is a degenerate longest-feasible baseline, not evidence of adaptive selection.

Collect supervised labels by evaluating every feasible predictor from the *same* actual or predicted current state on cached training episodes. Collect states under fixed (all four), random, power-oracle (`alpha=.5` for data generation only) and teacher-reset schedules. During training the target is MSE to the actual future embedding; during learned inference future embeddings are not available. Regress positive estimates with per-stride training-mean scaling and masked squared error (not log error). The selector sees recorded candidate actions, as it would see candidate planned actions during planning; this experiment does not choose actions. Longer-term rollout optimization, duration-conditioned prediction and end-to-end encoder training are subsequent steps, not implemented here.

## Install

From the root of the H-JEPA fork, on `adaptive-h-jepa`, unzip `adaptive_hjepa_experiment2.zip` alongside the Experiment 1 files. It adds only `learned.py`, `test_learned.py` and this README. Existing `adaptive_stride/run.py` and `core.py` are required. Use the same H-JEPA Python environment (PyTorch, numpy, matplotlib, h5py, hdf5plugin, OmegaConf, native model factory). Only load trusted local configurations and checkpoints; the original factory registers a Python eval resolver and full-object checkpoint loading uses pickle.

## Run

From `H-JEPA/h_jepa` in the existing environment:

```bash
export HJEPA_HOME=/your/actual/data/path
SRC="$HJEPA_HOME/experiments/adaptive_stride/fourroom/seed42"
BASE="$HJEPA_HOME/experiments/adaptive_stride_learned/fourroom"
```

`SRC` must contain `config.json`, `cache/embeddings.pt`, `checkpoints/predictor_k{1,2,4,8}.pt`, `results/thresholds.json` and optionally `checkpoints/position_probe.pt`. Those are all present in the shared seed42 archive. The original config.yaml is also needed to construct the native heads; by default the code uses the recorded original path. If paths changed, supply `--checkpoint /actual/backbone_object.ckpt --config /actual/config.yaml` (config hash must match). No original checkpoint is loaded for the exploratory cached-test smoke; fresh testing does load it and its normalizer. Checkpoint and normalizer hashes must match for fresh extraction. `--val-file` can relocate the original validation file.

**Smoke test** (explicitly exploratory; uses old inspected test episodes):

```bash
python adaptive_stride/learned.py --source "$SRC" --out "$BASE/smoke42" \
  --reuse-old-test --train-episodes 8 --selector-val-episodes 4 \
  --cal-episodes 4 --test-episodes 4 --epochs 1 --horizons 8 \
  --train-windows 1 --eval-windows 1 --collect-batch 8 --batch-size 16 \
  --alphas 0 0.5 1 --random-reps 1
```

**Pilot** (fresh episode test is the default):

```bash
python adaptive_stride/learned.py --source "$SRC" --out "$BASE/seed42" \
  --epochs 12 --horizons 8 16 32
```

The default trains on 950 of the 1000 cached training episodes, reserving 50 for selector early stopping. It calibrates on the original 50 calibration episodes; the previously inspected test episodes are excluded. It selects 50 other episodes from the original validation file, long enough for the largest horizon. The original backbone may already have used that validation file; these are fresh **to the adaptive experiment**, not necessarily the backbone. Eligibility is checked before training. If fewer than 50 new episodes exist, reduce `--test-episodes` (record reduced sample size), or provide `--new-test-file /path/independent_fourroom.h5` with separately collected, non-overlapping episodes in the same format. You are responsible for verifying independent-file trajectory disjointness and original-file identity if relocated (size is checked, not contents because original run did not record a dataset hash). If neither is possible, run with `--reuse-old-test` into a distinct output directory and label it exploratory. Never call that a fresh confirmation. No output directory may overwrite the original run or a previous nonempty run.

Repeat with the respective seed43/44 source directories and corresponding original checkpoint configs when available. The selector seed defaults to the original predictor training seed. Default `--split-seed 2026` keeps episode/window selection reproducible. Use GPU for real runs; `--device cpu` is for debugging. The MLP uses existing action embeddings, so the online cost of deriving those embeddings from raw actions is not included in the timing (the same precomputed inputs are used for every method).

## Calibration and evaluation

- Train only on original training episodes; select the MLP checkpoint on a separate subset of those episodes. The four predictors were trained previously on these training episodes, which is fine for this selector-only validation.
- Sweep the original absolute thresholds and a fixed alpha grid on autoregressive **calibration** windows. For each method and horizon, select the lowest calibration terminal MSE with mean selected hops at most H/2, H/4 or H/8. Save `operating_points.json` before reading fresh test observations. These are nominal calibration budgets, not guaranteed test budgets. Report achieved test hops, not just nominal budgets. Alpha is selected separately per horizon/budget and per method; the grid is shared by the two power-rule methods. Do not choose another alpha after looking at test results.
- Test fixed 1/2/4/8, threshold oracle, power oracle, learned selector, plus a separate per-window shuffled-stride control for every adaptive operating point. Each permutation preserves the exact multiset of selected strides and endpoint. All methods propagate predictions, not true future embeddings. Oracle candidates alone use future target scoring. The oracle is greedy, not a global optimum or a formal upper bound.
- Terminal L2 MSE, decoded position error (if probe exists), selected hops, actual predictor calls and selector calls. Synchronized single-window serial rollout latency includes action feature gathering, selector, dispatch and predictor, but excludes target scoring, CPU-to-device transfer and raw-observation/action embedding, planning and environment interaction. Timing includes Python overhead; no claim of deployment speedup from the oracle or precomputed random schedules. Random schedules are controls, not deployable policies generated without a prior adaptive rollout.
- Compare learned vs fixed at observed hop and latency budgets and vs its own matched random. Bootstrap paired differences against matched random by episode (2,000 resamples); these are single-seed intervals conditional on frozen choices. Repeat across seeds before claiming robustness. Report all operating points, including failures and degenerate fixed-length selections. Lower latent error alone is not planning success.

## Results

All outputs go in the new directory (`$BASE/seed42`):

- `selector.pt`, `config.json` (input hashes, split IDs, model dimensions, test status), `selector_training.csv`, `selector_validation.csv`.
- `calibration.csv`, `operating_points.json` (frozen before test inference).
- `test_rollouts.csv` (per-window error, cost, actual stride sequence), `summary.csv`, `paired_random.csv`.
- `hops.png`, `mean_rollout_ms.png`, self-contained `report.html`.

Share `report.html`, `summary.csv`, `paired_random.csv`, `config.json` and preferably the raw CSVs. Do not put weights, caches or datasets into Git.

Success: a learned policy improves prediction error at comparable cost, or reduces measured cost at comparable error, relative to fixed schedules; beating its matched random control supports learnable context-dependent placement. Recovering part of the oracle gain is useful; matching it is not required. A negative result is also informative: local error estimation may not capture long-horizon value, and the next step may be rollout-based learning. This is not a test of whether the final end-to-end adaptive architecture works.

## Tests and status

```bash
cd adaptive_stride
OMP_NUM_THREADS=1 python -m unittest -v test_learned
```

Five tests cover masking/tie breaking, padded action features, actual selected predictor calls and target exclusion, autoregressive propagation, and a synthetic end-to-end train/calibrate/test/report run including exact random schedule matching. Tested locally with CPU toy predictors. Inspected real seed42 cache metadata, shape and checkpoint serialization; the native H-JEPA factory/config/GPU integration and real learned performance have **not** been tested here. Run the smoke first.
