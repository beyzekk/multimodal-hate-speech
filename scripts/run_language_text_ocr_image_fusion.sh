#!/usr/bin/env bash
set -euo pipefail

BACKEND="${1:-all}"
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

run_backend() {
  local backend="$1"
  local tr_index="$2"
  local en_index="$3"
  local suffix="$4"

  run_if_needed "results/tr_text_ocr_image_electra_convnext_${suffix}_gated" \
    "${PYTHON_BIN}" scripts/train_text_image_classifier.py \
      --index "${tr_index}" \
      --input-mode text_ocr \
      --text-model-name dbmdz/electra-base-turkish-cased-discriminator \
      --image-encoder timm \
      --image-model-name convnext_tiny.fb_in22k_ft_in1k \
      --image-pretrained true \
      --fusion gated \
      --output-dir "results/tr_text_ocr_image_electra_convnext_${suffix}_gated" \
      --epochs 3 \
      --batch-size 8 \
      --gradient-accumulation-steps 2 \
      --eval-batch-size 16 \
      --max-images-per-example 4 \
      --class-weight balanced \
      --device cuda \
      --fp16

  run_if_needed "results/tr_text_ocr_image_berturk_clip_${suffix}_gated" \
    "${PYTHON_BIN}" scripts/train_text_image_classifier.py \
      --index "${tr_index}" \
      --input-mode text_ocr \
      --text-model-name dbmdz/bert-base-turkish-cased \
      --image-encoder open_clip \
      --image-model-name ViT-B-32 \
      --image-pretrained laion2b_s34b_b79k \
      --fusion gated \
      --output-dir "results/tr_text_ocr_image_berturk_clip_${suffix}_gated" \
      --epochs 3 \
      --batch-size 8 \
      --gradient-accumulation-steps 2 \
      --eval-batch-size 16 \
      --max-images-per-example 4 \
      --class-weight balanced \
      --device cuda \
      --fp16

  run_if_needed "results/en_text_ocr_image_roberta_efficientnet_${suffix}_gated" \
    "${PYTHON_BIN}" scripts/train_text_image_classifier.py \
      --index "${en_index}" \
      --input-mode text_ocr \
      --text-model-name roberta-base \
      --image-encoder torchvision \
      --image-model-name efficientnet_b0 \
      --image-pretrained default \
      --fusion gated \
      --output-dir "results/en_text_ocr_image_roberta_efficientnet_${suffix}_gated" \
      --epochs 3 \
      --batch-size 8 \
      --gradient-accumulation-steps 2 \
      --eval-batch-size 16 \
      --max-images-per-example 4 \
      --class-weight balanced \
      --device cuda \
      --fp16

  run_if_needed "results/en_text_ocr_image_bertweet_clip_${suffix}_gated" \
    "${PYTHON_BIN}" scripts/train_text_image_classifier.py \
      --index "${en_index}" \
      --input-mode text_ocr \
      --text-model-name vinai/bertweet-base \
      --max-length 128 \
      --image-encoder open_clip \
      --image-model-name ViT-B-32 \
      --image-pretrained laion2b_s34b_b79k \
      --fusion gated \
      --output-dir "results/en_text_ocr_image_bertweet_clip_${suffix}_gated" \
      --epochs 3 \
      --batch-size 4 \
      --gradient-accumulation-steps 4 \
      --eval-batch-size 8 \
      --max-images-per-example 4 \
      --class-weight balanced \
      --device cuda \
      --fp16
}

case "${BACKEND}" in
  paddle)
    run_backend \
      "PaddleOCR" \
      "data/processed/dataset_index_v2_paddleocr_docker_image_ocr_nonempty_tr.csv" \
      "data/processed/dataset_index_v2_paddleocr_docker_image_ocr_nonempty_en.csv" \
      "paddle"
    ;;
  deepseek)
    run_backend \
      "DeepSeek-OCR" \
      "data/processed/dataset_index_v2_deepseek_ocr_image_ocr_nonempty_tr.csv" \
      "data/processed/dataset_index_v2_deepseek_ocr_image_ocr_nonempty_en.csv" \
      "deepseek"
    ;;
  all)
    "$0" paddle
    "$0" deepseek
    ;;
  *)
    echo "Usage: $0 [paddle|deepseek|all]" >&2
    exit 2
    ;;
esac
