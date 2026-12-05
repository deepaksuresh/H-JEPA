# Experiment 1 — FourRoom threshold oracle

Add this directory to `h_jepa/adaptive_stride/` in your H-JEPA fork. Existing source files are unchanged. This is an offline diagnostic, not a new online planner. The code uses the native model factory, action embeddings, sequence action encoder and projected predictor in the `adaptive-h-jepa` branch. Only load trusted local PyTorch object checkpoints, normalizers, and config files (pickle and the repository's eval config resolver can execute code).

## Requirements and input

Use your existing H-JEPA Python environment (Python 3.11+, repository dependencies, pandas and matplotlib). Run from `h_jepa/`. Required data and baseline artifacts:

- `$HJEPA_HOME/fourroom_tp35_d1.h5` and `fourroom_tp35_d1_val.h5` (HDF5 keys: `ep_len`, `ep_offset`, `pixels`, `action`, optionally `xy`).
- `$HJEPA_HOME/ckpts/fourroom/fourroom_hjepa_l2/seed42/fourroom_hjepa_l2_object.ckpt` (two-level full model object, not Lightning state dict).
- `config.yaml` (resolved/composed training config) and `normalizer.pt` beside the checkpoint. `--config` overrides the config path. Stored RGB frames must match native training image dimensions; action alignment assumes actions at t cause the transition t -> t+1, as in the repository.

## Smoke run first

```bash
cd H-JEPA/h_jepa
export HJEPA_HOME=/your/actual/data/path
CKPT="$HJEPA_HOME/ckpts/fourroom/fourroom_hjepa_l2/seed42/fourroom_hjepa_l2_object.ckpt"
OUT="$HJEPA_HOME/experiments/adaptive_stride/fourroom/smoke42"
python adaptive_stride/run.py --checkpoint "$CKPT" --out "$OUT" --seed 42 \
  --train-episodes 8 --val-episodes 8 --epochs 1 --batch-size 16 \
  --horizons 8 --windows-per-episode 1 --random-reps 1 --threshold-count 3
```

`--device cpu` is available for debugging; use a GPU for real training. This smoke command checks repository/dataset compatibility, not the research hypothesis. If no eligible episodes exist at a given horizon, the script fails rather than changing the experiment silently.

## Pilot and confirmation

```bash
OUT="$HJEPA_HOME/experiments/adaptive_stride/fourroom/seed42"
python adaptive_stride/run.py --checkpoint "$CKPT" --out "$OUT" --seed 42 \
  --train-episodes 1000 --val-episodes 100 --epochs 7 --horizons 8 16 32
```

If real dataset episodes are too short for 32 L1 steps (160 environment steps), specify `--horizons 8 16` and document the change. `--train-episodes 0` uses all eligible training episodes (potentially large RAM/cache). Choose sizes on calibration data, not by test outcomes. Use separate run directories for each seed; `--reuse-cache` only reuses matching provenance embeddings, not trained predictor checkpoints. For independent replication repeat with seeds 43 and 44 and their corresponding baseline checkpoints; keep `--split-seed 2026` fixed so episode splits/windows stay comparable. A single run report contains episode-level SEM, not cross-training-seed uncertainty. Compare the three run summaries before drawing a conclusion.

## Design

Freeze both observation encoders and the L1 action embedder. Extract embeddings at every L1 timestep (5 environment steps) using window size 1. Train four native L2 action encoders + action embedding + predictor modules, each using a single state of context (intentional simplification of the original 3-state model). Same parameter shapes, sample starts and epochs across strides; equal max positional capacity. Each action encoder processes the actual k L1 actions preceding the target. No changes to the original model file; no SIGReg on frozen states; no stride selection during training. New predictors are randomly initialized, including k=2, so fixed controls are fair. The existing original model's planning result is a separate reference, not a directly comparable offline metric.

Disjoint episode subsets from the official validation file are used for early model selection/threshold calibration and test. Note that the backbone was already trained with the official validation set available, so this is a held-out test for the new predictor training, not a guarantee of a completely untouched backbone test. For publication use a fresh independently collected evaluation split if possible. Thresholds are pooled calibration error quantiles plus 0 and infinity; do not select the best test threshold and treat its score as unbiased. In autoregressive rollout, score candidates against their future encoded observations; only the selected predicted embedding goes into the next prediction. Pick longest feasible duration satisfying epsilon; fallback to 1 and record a violation. No overshoot. Fixed controls use the same models. Random controls permute each oracle schedule, matched in duration counts and hypothetical cost. The oracle is greedy, not a globally optimal schedule. It has privileged future information (including at final endpoints), so positive results only establish potential value, not deployable accuracy or a speedup. Long strides may skip important intermediate states. Compare terminal errors at common horizons; local teacher-forced errors are supplementary.

## Outputs

- `config.json`: arguments, source commit, input checkpoint/config/normalizer hashes, selected episode IDs and dataset metadata.
- `cache/embeddings.pt`: frozen state and action embeddings.
- `checkpoints/predictor_k{1,2,4,8}.pt`: best calibration-loss weights; optional linear position probe.
- `results/training.csv`, `calibration_errors.csv`, `per_transition_errors.csv`: training and local metrics.
- `results/rollout_metrics.csv`, `selected_strides.csv`, `thresholds.json`, `latency_ms.json`, `threshold_sweep.csv`, `summary.json`: rollout metrics and episode-level summaries. `actual_eval_ms` measures evaluation overhead including scoring and CPU synchronization, not pure inference. `selected_ms` sums median measured model-call latencies for selected durations; this excludes lookahead and selector cost. `candidate_ms` sums estimated model latency for all evaluated candidates. Fixed epsilon is blank in raw rows and -1 in aggregate.
- `figures/`: local predictor MSE, trajectory error, accuracy vs selected calls/estimated latency, threshold sensitivity, spatial stride scatter (not wall geometry), optional decoded position error.
- `report.html`: standalone shareable HTML with embedded plots, metrics and provenance.

Regenerate plots: `python adaptive_stride/report.py "$OUT"`. Share the HTML and summary CSV on Slack. Do not commit datasets, caches or weights to Git.

## Tests and limitations

From `h_jepa/adaptive_stride/`: `python -m unittest -v test_core`. Four unit tests cover longest feasible duration, fallback, no ground-truth reinjection, and exact common endpoint. Report generation and evaluation were smoke-tested on synthetic tensors. Real checkpoint loading, data format, model training and GPU evaluation have NOT been executed in the authoring environment; the smoke command is the necessary integration test. No real FourRoom numbers are included. Assumptions to check before a full run: HDF5 fields, action alignment, available episode lengths, and native model factory/checkpoint compatibility. Position probe is optional and should be validated against true positions before using it as strong evidence. This experiment does not implement a learned selector, a new hierarchy, or goal-directed planning.
