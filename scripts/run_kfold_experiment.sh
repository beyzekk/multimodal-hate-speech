#!/usr/bin/env bash
# Run one model/index combination across all k folds and aggregate the
# results. This is the generic engine used by run_kfold_text_stage.sh and
# run_kfold_multimodal_stage.sh; it is trainer-agnostic (works with
# train_text_classifier.py, train_image_classifier.py, and
# train_text_image_classifier.py alike) because all three rely on the same
# `split` column convention from hs_benchmark.data.
#
# Usage:
#   ./scripts/run_kfold_experiment.sh <trainer_script> <index_csv> <output_dir> <k> -- <trainer args...>
#
# Example:
#   ./scripts/run_kfold_experiment.sh \
#     scripts/train_text_classifier.py \
#     data/processed/dataset_index_v2_tr.csv \
#     results/kfold/tr_text_berturk \
#     10 \
#     -- --input-mode text --model-name dbmdz/bert-base-turkish-cased \
#        --epochs 5 --batch-size 32 --learning-rate 1e-5 --max-length 128 \
#        --device cuda --fp16
#
# Skips folds whose output already has test_metrics.json, so an interrupted
# run can simply be re-invoked with the same arguments.
#
# Set KFOLD_NO_VAL=1 to materialize a paper-matched 90/10 train/test split
# (no validation fold) instead of the default 80/10/10. Pair this with
# --no-early-stopping in the trainer args so the trainer doesn't expect a
# 'val' split either (see run_kfold_text_stage.sh, which sets both).
set -euo pipefail

if [[ $# -lt 5 ]]; then
  echo "Usage: $0 <trainer_script> <index_csv> <output_dir> <k> -- <trainer args...>" >&2
  exit 2
fi

TRAINER="$1"; shift
INDEX="$1"; shift
OUTPUT_DIR="$1"; shift
K="$1"; shift

if [[ "${1:-}" != "--" ]]; then
  echo "Expected '--' before trainer args, got '${1:-}'" >&2
  exit 2
fi
shift

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON:-$ROOT_DIR/.venv/bin/python}"
CACHE_DIR="${KFOLD_CACHE_DIR:-$ROOT_DIR/data/processed/.kfold_cache}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# Accepts both repo-relative paths (the common case, e.g. from the stage
# scripts) and absolute paths (e.g. ad-hoc invocations) without double-prefixing.
resolve_path() {
  local path="$1"
  if [[ "$path" = /* ]]; then
    printf '%s\n' "$path"
  else
    printf '%s\n' "$ROOT_DIR/$path"
  fi
}

TRAINER="$(resolve_path "$TRAINER")"
INDEX="$(resolve_path "$INDEX")"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Training Python not found: $PYTHON_BIN" >&2
  exit 1
fi
if [[ ! -f "$INDEX" ]]; then
  echo "Index not found: $INDEX" >&2
  exit 1
fi

mkdir -p "$CACHE_DIR" "$OUTPUT_DIR"
INDEX_STEM="$(basename "${INDEX%.csv}")"

NO_VAL="${KFOLD_NO_VAL:-0}"
MATERIALIZE_SUFFIX=""
MATERIALIZE_EXTRA_ARGS=()
if [[ "$NO_VAL" == "1" ]]; then
  MATERIALIZE_SUFFIX="_noval"
  MATERIALIZE_EXTRA_ARGS+=(--no-val)
fi

for (( FOLD=0; FOLD<K; FOLD++ )); do
  FOLD_OUTPUT_DIR="${OUTPUT_DIR}/fold${FOLD}"

  if [[ -f "${FOLD_OUTPUT_DIR}/test_metrics.json" ]]; then
    echo "[skip] fold ${FOLD}: ${FOLD_OUTPUT_DIR}"
    continue
  fi

  # Cached per-fold split materialization is shared across every model that
  # trains on this same index/k/no-val setting, so it is only computed once.
  # The _noval suffix keeps the paper-matched (90/10) and default (80/10/10)
  # materializations of the same index from colliding in the cache.
  FOLD_INDEX="${CACHE_DIR}/${INDEX_STEM}__k${K}_fold${FOLD}${MATERIALIZE_SUFFIX}.csv"
  if [[ ! -f "$FOLD_INDEX" ]]; then
    "$PYTHON_BIN" "$ROOT_DIR/scripts/materialize_kfold_split.py" \
      --index "$INDEX" --k "$K" --test-fold "$FOLD" --output "$FOLD_INDEX" \
      "${MATERIALIZE_EXTRA_ARGS[@]}"
  fi

  echo "[run] fold ${FOLD}: ${FOLD_OUTPUT_DIR}"
  "$PYTHON_BIN" "$TRAINER" \
    --index "$FOLD_INDEX" \
    --output-dir "$FOLD_OUTPUT_DIR" \
    "$@"
done

"$PYTHON_BIN" "$ROOT_DIR/scripts/aggregate_kfold_metrics.py" --output-dir "$OUTPUT_DIR" --k "$K"
