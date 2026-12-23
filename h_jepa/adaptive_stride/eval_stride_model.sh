#!/usr/bin/env bash
# Planning evaluation of one model with stride heads (the commands of RUN_STRIDE_TRAINING.md, sections 4 and 5).
# From h_jepa/:  bash adaptive_stride/eval_stride_model.sh <env> <levels> <model name> <seed> [planners]
#   env: fourroom | cube | ant      planners: orig fixed8 agree (default: all three on fourroom, else orig)
# Reads $HJEPA_HOME/ckpts/<env>/<model name>/seed<seed>/<model name>_object.ckpt and writes each planner's
# results beside it (orig/, fixed8/, rec/, agree/, thresholds.json).
# SHARDS=n splits every evaluation over n processes (default 6); EXTRA="..." adds overrides to every
# evaluation; DRY_RUN=1 prints the commands only.
# A planner whose metrics.yaml exists is skipped, so an interrupted call can be repeated.
set -e
ENV=$1 LEVELS=$2 NAME=$3 SEED=$4
PLANNERS=${5:-$([ "$ENV" = fourroom ] && echo "orig fixed8 agree" || echo "orig")}
SHARDS=${SHARDS:-6}
RUN="$HJEPA_HOME/ckpts/$ENV/$NAME/seed$SEED"
C="--config-name ${ENV}_l$LEVELS seed=$SEED policy=$RUN/${NAME}_object.ckpt $EXTRA"
HEADS=$(for level in $(seq 2 "$LEVELS"); do printf '+stride.heads.level%s=model ' "$level"; done)

run() { if [ -n "$DRY_RUN" ]; then echo "$@"; else "$@"; fi; }

evaluate() {  # <output dir> <overrides...>: all shards at once, then once more to write metrics.yaml
  local out=$1; shift
  [ -f "$RUN/$out/metrics.yaml" ] && { echo "$out: done"; return; }
  for i in $(seq 0 $((SHARDS - 1))); do
    run python eval.py $C output.dir="$out" "$@" "+eval.shard=[$i,$SHARDS]" &
  done
  wait
  run python eval.py $C output.dir="$out" "$@"
}

for planner in $PLANNERS; do
  case $planner in
    orig) evaluate orig ;;
    fixed8) evaluate fixed8 $HEADS +stride.mode=fixed +stride.fixed=8 +stride.log="$RUN/fixed8/stride_log" ;;
    agree)
      if [ ! -f "$RUN/thresholds.json" ]; then
        evaluate rec $HEADS eval.num_eval=10 +stride.mode=record +stride.log="$RUN/rec/stride_log"
        run python adaptive_stride/stride_thresholds.py "$RUN/rec/stride_log" "$RUN/thresholds.json"
      fi
      evaluate agree $HEADS +stride.mode=agree +stride.thresholds="$RUN/thresholds.json" +stride.log="$RUN/agree/stride_log" ;;
    *) echo "unknown planner: $planner"; exit 1 ;;
  esac
done
