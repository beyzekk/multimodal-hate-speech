#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT_DIR/.venv/bin/python}"
BACKEND="${1:-all}"

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

if [[ ! -x "$PYTHON" ]]; then
  echo "Training Python not found: $PYTHON" >&2
  exit 1
fi

run_experiment() {
  local index="$1"
  local input_mode="$2"
  local model_name="$3"
  local output_dir="$4"
  shift 4

  if [[ -f "$ROOT_DIR/$output_dir/test_metrics.json" ]]; then
    echo "Skipping completed run: $output_dir"
    return
  fi
  if [[ ! -f "$ROOT_DIR/$index" ]]; then
    echo "Required index not found: $index" >&2
    exit 1
  fi

  echo "Running: $output_dir"
  "$PYTHON" "$ROOT_DIR/scripts/train_text_classifier.py" \
    --index "$ROOT_DIR/$index" \
    --input-mode "$input_mode" \
    --model-name "$model_name" \
    --output-dir "$ROOT_DIR/$output_dir" \
    --epochs 3 \
    --device cuda \
    --fp16 \
    "$@"
}

run_backend() {
  local backend="$1"
  local index_prefix="$2"

  for input_mode in ocr text_ocr; do
    run_experiment \
      "${index_prefix}_tr.csv" "$input_mode" \
      dbmdz/bert-base-turkish-cased \
      "results/tr_${input_mode}_berturk_${backend}" \
      --batch-size 16 --eval-batch-size 32

    run_experiment \
      "${index_prefix}_tr.csv" "$input_mode" \
      dbmdz/electra-base-turkish-cased-discriminator \
      "results/tr_${input_mode}_electra_${backend}" \
      --batch-size 16 --eval-batch-size 32

    run_experiment \
      "${index_prefix}_en.csv" "$input_mode" \
      roberta-base \
      "results/en_${input_mode}_roberta_${backend}" \
      --batch-size 16 --eval-batch-size 32

    run_experiment \
      "${index_prefix}_en.csv" "$input_mode" \
      vinai/bertweet-base \
      "results/en_${input_mode}_bertweet_${backend}" \
      --max-length 128 --batch-size 4 \
      --gradient-accumulation-steps 4 --eval-batch-size 16
  done
}

case "$BACKEND" in
  paddle)
    run_backend paddle data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty
    ;;
  deepseek)
    run_backend deepseek data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty
    ;;
  all)
    run_backend paddle data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty
    run_backend deepseek data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty
    ;;
  *)
    echo "Usage: $0 [paddle|deepseek|all]" >&2
    exit 2
    ;;
esac
