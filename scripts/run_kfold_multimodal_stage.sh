#!/usr/bin/env bash
# 10-fold cross-validation for the modality settings that have no equivalent
# in Toraman et al. 2022 (LREC): image-only, text+image, and
# text+OCR+image. There is no published hyperparameter set to match here --
# these architectures (frozen image encoder, gated fusion, MLP classifier
# head) are specific to this project -- so this script keeps the exact
# hyperparameters already used for the single-split runs in
# results/*_image_*, run_language_text_image_fusion.sh, and
# run_language_text_ocr_image_fusion.sh. Only the evaluation protocol
# changes: 10-fold CV instead of one fixed split, so per-class F1 (especially
# `Hate`, which has as few as 34 English examples in some OCR/image subsets)
# gets a mean +/- std instead of a single noisy number.
#
# Prerequisite: scripts/make_kfold_column.py must already have written a
# `fold` column to dataset_index_v2.csv and propagated it to every index
# used below (see docs/KFOLD_PROTOCOL.md).
#
# Usage:
#   ./scripts/run_kfold_multimodal_stage.sh [image|text_image|text_ocr_image|all] [paddle|deepseek|all] [tr|en|all]
#
# Note: OCR backend only applies to the text_ocr_image stage (image-only and
# text+image use the PaddleOCR image-nonempty index purely to select which
# tweets have a readable image; OCR text itself is not part of their input).
#
# GPU underused (high nvidia-smi utilization%% but only a few GB of VRAM)?
# The 3rd argument splits the matrix by language so TR and EN can run as two
# concurrent processes on the same GPU:
#
#   ./scripts/run_kfold_multimodal_stage.sh all all tr &
#   ./scripts/run_kfold_multimodal_stage.sh all all en &
#   wait
set -euo pipefail

STAGE="${1:-all}"
OCR_BACKEND="${2:-all}"
LANG_FILTER="${3:-all}"   # tr | en | all -- lets TR/EN run as separate concurrent processes

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNNER="$ROOT_DIR/scripts/run_kfold_experiment.sh"
IMAGE_TRAINER="scripts/train_image_classifier.py"
FUSION_TRAINER="scripts/train_text_image_classifier.py"

K="${KFOLD_K:-10}"
OUT_ROOT="${KFOLD_OUTPUT_ROOT:-results/kfold}"

# DataLoader worker processes: overlaps CPU-side image decoding/tokenization
# with GPU compute. Lower this if running two language processes in
# parallel and the CPU becomes the bottleneck instead.
NUM_WORKERS="${KFOLD_NUM_WORKERS:-4}"

TR_IMAGE_INDEX="data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_tr.csv"
EN_IMAGE_INDEX="data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_en.csv"

# ---------------------------------------------------------------------------
# Stage 1: image-only (frozen encoder + linear head)
# ---------------------------------------------------------------------------
run_image_only_lang() {
  local lang="$1"
  local index="$2"

  "$RUNNER" "$IMAGE_TRAINER" "$index" "${OUT_ROOT}/${lang}_image_resnet50" "$K" -- \
    --encoder torchvision --model-name resnet50 --pretrained default \
    --epochs 10 --batch-size 32 --eval-batch-size 64 --learning-rate 1e-3 \
    --max-images-per-example 4 --num-workers "$NUM_WORKERS" --device cuda --fp16

  "$RUNNER" "$IMAGE_TRAINER" "$index" "${OUT_ROOT}/${lang}_image_efficientnet_b0" "$K" -- \
    --encoder torchvision --model-name efficientnet_b0 --pretrained default \
    --epochs 10 --batch-size 32 --eval-batch-size 64 --learning-rate 1e-3 \
    --max-images-per-example 4 --num-workers "$NUM_WORKERS" --device cuda --fp16

  "$RUNNER" "$IMAGE_TRAINER" "$index" "${OUT_ROOT}/${lang}_image_convnext_tiny" "$K" -- \
    --encoder timm --model-name convnext_tiny.fb_in22k_ft_in1k --pretrained true \
    --epochs 10 --batch-size 32 --eval-batch-size 64 --learning-rate 1e-3 \
    --max-images-per-example 4 --num-workers "$NUM_WORKERS" --device cuda --fp16

  "$RUNNER" "$IMAGE_TRAINER" "$index" "${OUT_ROOT}/${lang}_image_clip_vitb32" "$K" -- \
    --encoder open_clip --model-name ViT-B-32 --pretrained laion2b_s34b_b79k \
    --epochs 10 --batch-size 32 --eval-batch-size 64 --learning-rate 1e-3 \
    --max-images-per-example 4 --num-workers "$NUM_WORKERS" --device cuda --fp16
}

run_image_only() {
  case "$LANG_FILTER" in
    tr) run_image_only_lang tr "$TR_IMAGE_INDEX" ;;
    en) run_image_only_lang en "$EN_IMAGE_INDEX" ;;
    all)
      run_image_only_lang tr "$TR_IMAGE_INDEX"
      run_image_only_lang en "$EN_IMAGE_INDEX"
      ;;
    *) echo "Unknown language filter: $LANG_FILTER (expected tr|en|all)" >&2; exit 2 ;;
  esac
}

# ---------------------------------------------------------------------------
# Stage 2: text + image (gated fusion, first-round best encoder pairing)
# ---------------------------------------------------------------------------
run_text_image_tr() {
  "$RUNNER" "$FUSION_TRAINER" "$TR_IMAGE_INDEX" "${OUT_ROOT}/tr_text_image_electra_convnext_gated" "$K" -- \
    --input-mode text --text-model-name dbmdz/electra-base-turkish-cased-discriminator \
    --image-encoder timm --image-model-name convnext_tiny.fb_in22k_ft_in1k --image-pretrained true \
    --fusion gated --epochs 3 --batch-size 8 --gradient-accumulation-steps 2 \
    --eval-batch-size 16 --max-images-per-example 4 --class-weight balanced \
    --num-workers "$NUM_WORKERS" --device cuda --fp16

  "$RUNNER" "$FUSION_TRAINER" "$TR_IMAGE_INDEX" "${OUT_ROOT}/tr_text_image_berturk_clip_gated" "$K" -- \
    --input-mode text --text-model-name dbmdz/bert-base-turkish-cased \
    --image-encoder open_clip --image-model-name ViT-B-32 --image-pretrained laion2b_s34b_b79k \
    --fusion gated --epochs 3 --batch-size 8 --gradient-accumulation-steps 2 \
    --eval-batch-size 16 --max-images-per-example 4 --class-weight balanced \
    --num-workers "$NUM_WORKERS" --device cuda --fp16
}

run_text_image_en() {
  "$RUNNER" "$FUSION_TRAINER" "$EN_IMAGE_INDEX" "${OUT_ROOT}/en_text_image_roberta_efficientnet_gated" "$K" -- \
    --input-mode text --text-model-name roberta-base \
    --image-encoder torchvision --image-model-name efficientnet_b0 --image-pretrained default \
    --fusion gated --epochs 3 --batch-size 8 --gradient-accumulation-steps 2 \
    --eval-batch-size 16 --max-images-per-example 4 --class-weight balanced \
    --num-workers "$NUM_WORKERS" --device cuda --fp16

  "$RUNNER" "$FUSION_TRAINER" "$EN_IMAGE_INDEX" "${OUT_ROOT}/en_text_image_bertweet_clip_gated" "$K" -- \
    --input-mode text --text-model-name vinai/bertweet-base --max-length 128 \
    --image-encoder open_clip --image-model-name ViT-B-32 --image-pretrained laion2b_s34b_b79k \
    --fusion gated --epochs 3 --batch-size 4 --gradient-accumulation-steps 4 \
    --eval-batch-size 8 --max-images-per-example 4 --class-weight balanced \
    --num-workers "$NUM_WORKERS" --device cuda --fp16
}

run_text_image() {
  case "$LANG_FILTER" in
    tr) run_text_image_tr ;;
    en) run_text_image_en ;;
    all) run_text_image_tr; run_text_image_en ;;
    *) echo "Unknown language filter: $LANG_FILTER (expected tr|en|all)" >&2; exit 2 ;;
  esac
}

# ---------------------------------------------------------------------------
# Stage 3: text + OCR + image (gated fusion, full multimodal)
# ---------------------------------------------------------------------------
run_text_ocr_image_tr() {
  local tr_index="$1" suffix="$2"

  "$RUNNER" "$FUSION_TRAINER" "$tr_index" \
    "${OUT_ROOT}/tr_text_ocr_image_electra_convnext_${suffix}_gated" "$K" -- \
    --input-mode text_ocr --text-model-name dbmdz/electra-base-turkish-cased-discriminator \
    --image-encoder timm --image-model-name convnext_tiny.fb_in22k_ft_in1k --image-pretrained true \
    --fusion gated --epochs 3 --batch-size 8 --gradient-accumulation-steps 2 \
    --eval-batch-size 16 --max-images-per-example 4 --class-weight balanced \
    --num-workers "$NUM_WORKERS" --device cuda --fp16

  "$RUNNER" "$FUSION_TRAINER" "$tr_index" \
    "${OUT_ROOT}/tr_text_ocr_image_berturk_clip_${suffix}_gated" "$K" -- \
    --input-mode text_ocr --text-model-name dbmdz/bert-base-turkish-cased \
    --image-encoder open_clip --image-model-name ViT-B-32 --image-pretrained laion2b_s34b_b79k \
    --fusion gated --epochs 3 --batch-size 8 --gradient-accumulation-steps 2 \
    --eval-batch-size 16 --max-images-per-example 4 --class-weight balanced \
    --num-workers "$NUM_WORKERS" --device cuda --fp16
}

run_text_ocr_image_en() {
  local en_index="$1" suffix="$2"

  "$RUNNER" "$FUSION_TRAINER" "$en_index" \
    "${OUT_ROOT}/en_text_ocr_image_roberta_efficientnet_${suffix}_gated" "$K" -- \
    --input-mode text_ocr --text-model-name roberta-base \
    --image-encoder torchvision --image-model-name efficientnet_b0 --image-pretrained default \
    --fusion gated --epochs 3 --batch-size 8 --gradient-accumulation-steps 2 \
    --eval-batch-size 16 --max-images-per-example 4 --class-weight balanced \
    --num-workers "$NUM_WORKERS" --device cuda --fp16

  "$RUNNER" "$FUSION_TRAINER" "$en_index" \
    "${OUT_ROOT}/en_text_ocr_image_bertweet_clip_${suffix}_gated" "$K" -- \
    --input-mode text_ocr --text-model-name vinai/bertweet-base --max-length 128 \
    --image-encoder open_clip --image-model-name ViT-B-32 --image-pretrained laion2b_s34b_b79k \
    --fusion gated --epochs 3 --batch-size 4 --gradient-accumulation-steps 4 \
    --eval-batch-size 8 --max-images-per-example 4 --class-weight balanced \
    --num-workers "$NUM_WORKERS" --device cuda --fp16
}

run_text_ocr_image_backend() {
  local backend="$1" tr_index="$2" en_index="$3" suffix="$4"
  case "$LANG_FILTER" in
    tr) run_text_ocr_image_tr "$tr_index" "$suffix" ;;
    en) run_text_ocr_image_en "$en_index" "$suffix" ;;
    all)
      run_text_ocr_image_tr "$tr_index" "$suffix"
      run_text_ocr_image_en "$en_index" "$suffix"
      ;;
    *) echo "Unknown language filter: $LANG_FILTER (expected tr|en|all)" >&2; exit 2 ;;
  esac
}

run_text_ocr_image() {
  case "$OCR_BACKEND" in
    paddle)
      run_text_ocr_image_backend paddle \
        data/processed/dataset_index_v2_paddleocr_docker_image_ocr_nonempty_tr.csv \
        data/processed/dataset_index_v2_paddleocr_docker_image_ocr_nonempty_en.csv \
        paddle
      ;;
    deepseek)
      run_text_ocr_image_backend deepseek \
        data/processed/dataset_index_v2_deepseek_ocr_image_ocr_nonempty_tr.csv \
        data/processed/dataset_index_v2_deepseek_ocr_image_ocr_nonempty_en.csv \
        deepseek
      ;;
    all)
      run_text_ocr_image_backend paddle \
        data/processed/dataset_index_v2_paddleocr_docker_image_ocr_nonempty_tr.csv \
        data/processed/dataset_index_v2_paddleocr_docker_image_ocr_nonempty_en.csv \
        paddle
      run_text_ocr_image_backend deepseek \
        data/processed/dataset_index_v2_deepseek_ocr_image_ocr_nonempty_tr.csv \
        data/processed/dataset_index_v2_deepseek_ocr_image_ocr_nonempty_en.csv \
        deepseek
      ;;
    *)
      echo "Unknown OCR backend: $OCR_BACKEND (expected paddle|deepseek|all)" >&2
      exit 2
      ;;
  esac
}

case "$STAGE" in
  image)
    run_image_only
    ;;
  text_image)
    run_text_image
    ;;
  text_ocr_image)
    run_text_ocr_image
    ;;
  all)
    run_image_only
    run_text_image
    run_text_ocr_image
    ;;
  *)
    echo "Usage: $0 [image|text_image|text_ocr_image|all] [paddle|deepseek|all] [tr|en|all]" >&2
    exit 2
    ;;
esac
