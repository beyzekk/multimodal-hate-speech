#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON:-.venv/bin/python}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

run_if_needed() {
  local output_dir="$1"
  shift
  if [[ -f "${output_dir}/test_metrics.json" ]]; then
    echo "[skip] ${output_dir}"
    return
  fi
  echo "[run] ${output_dir}"
  "$@"
}

run_if_needed "results/tr_text_electra_image_subset" \
  "${PYTHON_BIN}" scripts/train_text_classifier.py \
    --index data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_tr.csv \
    --input-mode text \
    --model-name dbmdz/electra-base-turkish-cased-discriminator \
    --output-dir results/tr_text_electra_image_subset \
    --epochs 3 \
    --batch-size 16 \
    --eval-batch-size 32 \
    --device cuda \
    --fp16

run_if_needed "results/tr_text_berturk_image_subset" \
  "${PYTHON_BIN}" scripts/train_text_classifier.py \
    --index data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_tr.csv \
    --input-mode text \
    --model-name dbmdz/bert-base-turkish-cased \
    --output-dir results/tr_text_berturk_image_subset \
    --epochs 3 \
    --batch-size 16 \
    --eval-batch-size 32 \
    --device cuda \
    --fp16

run_if_needed "results/en_text_roberta_image_subset" \
  "${PYTHON_BIN}" scripts/train_text_classifier.py \
    --index data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_en.csv \
    --input-mode text \
    --model-name roberta-base \
    --output-dir results/en_text_roberta_image_subset \
    --epochs 3 \
    --batch-size 16 \
    --eval-batch-size 32 \
    --device cuda \
    --fp16

run_if_needed "results/en_text_bertweet_image_subset" \
  "${PYTHON_BIN}" scripts/train_text_classifier.py \
    --index data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_en.csv \
    --input-mode text \
    --model-name vinai/bertweet-base \
    --output-dir results/en_text_bertweet_image_subset \
    --max-length 128 \
    --epochs 3 \
    --batch-size 4 \
    --gradient-accumulation-steps 4 \
    --eval-batch-size 16 \
    --device cuda \
    --fp16
