#!/usr/bin/env bash
# 10-fold cross-validation for every pure-text-encoder stage: text-only,
# OCR-only, and text+OCR. Hyperparameters default to the ones used by
# Toraman et al. 2022 (LREC), "Large-Scale Hate Speech Detection with
# Cross-Domain Transfer" -- the paper that produced this dataset -- so that
# our numbers are directly comparable to theirs:
#
#   epochs=5, batch_size=32, learning_rate=1e-5, max_length=128,
#   AdamW optimizer, 10-fold cross-validation, weighted P/R/F1 reported
#   (see scripts/aggregate_kfold_metrics.py). Per-fold split is 90% train /
#   10% test with NO validation set (KFOLD_NO_VAL=1 below), and every model
#   trains for a fixed 5 epochs with the final epoch's model evaluated
#   (--no-early-stopping) -- matching the paper's protocol exactly, since it
#   never mentions validation-based checkpoint selection.
#
# This script does NOT cover image-only / text+image / text+OCR+image --
# those architectures (frozen image encoder, gated fusion, MLP head) have no
# equivalent in the paper, so there is nothing in it to match hyperparameters
# against. See scripts/run_kfold_multimodal_stage.sh for those, which keep
# our own existing hyperparameters and only add the k-fold loop.
#
# Prerequisite: scripts/make_kfold_column.py must already have written a
# `fold` column to dataset_index_v2.csv and propagated it to every index
# used below (see docs/KFOLD_PROTOCOL.md).
#
# Usage:
#   ./scripts/run_kfold_text_stage.sh [text|ocr|text_ocr|all] [paddle|deepseek|all] [tr|en|all]
#
# Examples:
#   ./scripts/run_kfold_text_stage.sh text                # text-only, all 7 models
#   ./scripts/run_kfold_text_stage.sh ocr paddle           # OCR-only, PaddleOCR backend only
#   ./scripts/run_kfold_text_stage.sh all all              # everything
#
# GPU underused (high nvidia-smi utilization%% but only a few GB of VRAM)?
# The 3rd argument splits the matrix by language so TR and EN can run as two
# concurrent processes on the same GPU -- BERT-base at batch=32/seq_len=128
# only needs ~3-4GB, so two jobs comfortably fit on a 12GB+ card together:
#
#   ./scripts/run_kfold_text_stage.sh all all tr &
#   ./scripts/run_kfold_text_stage.sh all all en &
#   wait
set -euo pipefail

STAGE="${1:-all}"
OCR_BACKEND="${2:-all}"
LANG_FILTER="${3:-all}"   # tr | en | all -- lets TR/EN run as separate concurrent processes

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNNER="$ROOT_DIR/scripts/run_kfold_experiment.sh"
TRAINER="scripts/train_text_classifier.py"

# Paper-matched split: 90% train / 10% test per fold, no validation set.
# See run_kfold_experiment.sh and materialize_kfold_split.py --no-val.
export KFOLD_NO_VAL=1

K="${KFOLD_K:-10}"
EPOCHS="${KFOLD_EPOCHS:-5}"
LR="${KFOLD_LR:-1e-5}"
MAX_LEN="${KFOLD_MAX_LEN:-128}"
BATCH="${KFOLD_BATCH:-32}"
EVAL_BATCH="${KFOLD_EVAL_BATCH:-128}"
OUT_ROOT="${KFOLD_OUTPUT_ROOT:-results/kfold}"

# DataLoader worker processes: overlaps CPU tokenization with GPU compute.
# If nvidia-smi shows high GPU utilization% but low memory use, the GPU is
# usually sitting idle waiting on single-process tokenization -- this fixes
# that without touching any training hyperparameter. Lower this if running
# two language processes in parallel and the CPU becomes the bottleneck
# instead (e.g. KFOLD_NUM_WORKERS=2 each, for 4 total on a modest CPU).
NUM_WORKERS="${KFOLD_NUM_WORKERS:-4}"

# BERTweet is the same size class as the other base encoders, so once real
# GPU headroom is confirmed (see the module docstring) it trains directly at
# the paper's physical batch=32 like everything else -- no gradient
# accumulation needed, which also removes 7 extra Python-loop iterations per
# optimizer step. Override KFOLD_BERTWEET_BATCH/KFOLD_BERTWEET_GRAD_ACCUM if
# a smaller GPU needs the old 4x8 accumulation path back.
BERTWEET_BATCH="${KFOLD_BERTWEET_BATCH:-32}"
BERTWEET_GRAD_ACCUM="${KFOLD_BERTWEET_GRAD_ACCUM:-1}"
BERTWEET_EVAL_BATCH="${KFOLD_BERTWEET_EVAL_BATCH:-64}"

run_text_only_tr() {
  "$RUNNER" "$TRAINER" data/processed/dataset_index_v2_tr.csv \
    "${OUT_ROOT}/tr_text_berturk" "$K" -- \
    --input-mode text --model-name dbmdz/bert-base-turkish-cased \
    --max-length "$MAX_LEN" --epochs "$EPOCHS" --learning-rate "$LR" \
    --batch-size "$BATCH" --eval-batch-size "$EVAL_BATCH" --num-workers "$NUM_WORKERS" \
    --device cuda --fp16 --no-early-stopping

  "$RUNNER" "$TRAINER" data/processed/dataset_index_v2_tr.csv \
    "${OUT_ROOT}/tr_text_electra" "$K" -- \
    --input-mode text --model-name dbmdz/electra-base-turkish-cased-discriminator \
    --max-length "$MAX_LEN" --epochs "$EPOCHS" --learning-rate "$LR" \
    --batch-size "$BATCH" --eval-batch-size "$EVAL_BATCH" --num-workers "$NUM_WORKERS" \
    --device cuda --fp16 --no-early-stopping

  # Matches dataset_v2/readme.md's own reference baseline (bert-base-turkish-uncased)
  # -- check this one first if you want a sanity check against a published number.
  "$RUNNER" "$TRAINER" data/processed/dataset_index_v2_tr.csv \
    "${OUT_ROOT}/tr_text_berturk_uncased" "$K" -- \
    --input-mode text --model-name dbmdz/bert-base-turkish-uncased \
    --max-length "$MAX_LEN" --epochs "$EPOCHS" --learning-rate "$LR" \
    --batch-size "$BATCH" --eval-batch-size "$EVAL_BATCH" --num-workers "$NUM_WORKERS" \
    --device cuda --fp16 --no-early-stopping
}

run_text_only_en() {
  "$RUNNER" "$TRAINER" data/processed/dataset_index_v2_en.csv \
    "${OUT_ROOT}/en_text_roberta" "$K" -- \
    --input-mode text --model-name roberta-base \
    --max-length "$MAX_LEN" --epochs "$EPOCHS" --learning-rate "$LR" \
    --batch-size "$BATCH" --eval-batch-size "$EVAL_BATCH" --num-workers "$NUM_WORKERS" \
    --device cuda --fp16 --no-early-stopping

  "$RUNNER" "$TRAINER" data/processed/dataset_index_v2_en.csv \
    "${OUT_ROOT}/en_text_bertweet" "$K" -- \
    --input-mode text --model-name vinai/bertweet-base \
    --max-length "$MAX_LEN" --epochs "$EPOCHS" --learning-rate "$LR" \
    --batch-size "$BERTWEET_BATCH" --gradient-accumulation-steps "$BERTWEET_GRAD_ACCUM" \
    --eval-batch-size "$BERTWEET_EVAL_BATCH" --num-workers "$NUM_WORKERS" \
    --device cuda --fp16 --no-early-stopping

  # Matches dataset_v2/readme.md's own reference baseline (bert-base-uncased).
  "$RUNNER" "$TRAINER" data/processed/dataset_index_v2_en.csv \
    "${OUT_ROOT}/en_text_bert_uncased" "$K" -- \
    --input-mode text --model-name bert-base-uncased \
    --max-length "$MAX_LEN" --epochs "$EPOCHS" --learning-rate "$LR" \
    --batch-size "$BATCH" --eval-batch-size "$EVAL_BATCH" --num-workers "$NUM_WORKERS" \
    --device cuda --fp16 --no-early-stopping

  # DeBERTa-v3 raises "Attempting to unscale FP16 gradients" under plain
  # float16 autocast (a known DeBERTa-v2/v3 + GradScaler incompatibility) --
  # use --bf16 instead of --fp16 for this one model. bf16 needs no loss
  # scaling at all, so it sidesteps the issue; requires Ampere/Blackwell+.
  "$RUNNER" "$TRAINER" data/processed/dataset_index_v2_en.csv \
    "${OUT_ROOT}/en_text_deberta_v3" "$K" -- \
    --input-mode text --model-name microsoft/deberta-v3-base \
    --max-length "$MAX_LEN" --epochs "$EPOCHS" --learning-rate "$LR" \
    --batch-size "$BATCH" --eval-batch-size "$EVAL_BATCH" --num-workers "$NUM_WORKERS" \
    --device cuda --bf16 --no-early-stopping
}

run_text_only() {
  case "$LANG_FILTER" in
    tr) run_text_only_tr ;;
    en) run_text_only_en ;;
    all) run_text_only_tr; run_text_only_en ;;
    *) echo "Unknown language filter: $LANG_FILTER (expected tr|en|all)" >&2; exit 2 ;;
  esac
}

run_ocr_backend_tr() {
  local backend="$1" input_mode="$2" index_prefix="$3" out_suffix="$4"

  "$RUNNER" "$TRAINER" "${index_prefix}_tr.csv" \
    "${OUT_ROOT}/tr_${out_suffix}_berturk_${backend}" "$K" -- \
    --input-mode "$input_mode" --model-name dbmdz/bert-base-turkish-cased \
    --max-length "$MAX_LEN" --epochs "$EPOCHS" --learning-rate "$LR" \
    --batch-size "$BATCH" --eval-batch-size "$EVAL_BATCH" --num-workers "$NUM_WORKERS" \
    --device cuda --fp16 --no-early-stopping

  "$RUNNER" "$TRAINER" "${index_prefix}_tr.csv" \
    "${OUT_ROOT}/tr_${out_suffix}_electra_${backend}" "$K" -- \
    --input-mode "$input_mode" --model-name dbmdz/electra-base-turkish-cased-discriminator \
    --max-length "$MAX_LEN" --epochs "$EPOCHS" --learning-rate "$LR" \
    --batch-size "$BATCH" --eval-batch-size "$EVAL_BATCH" --num-workers "$NUM_WORKERS" \
    --device cuda --fp16 --no-early-stopping
}

run_ocr_backend_en() {
  local backend="$1" input_mode="$2" index_prefix="$3" out_suffix="$4"

  "$RUNNER" "$TRAINER" "${index_prefix}_en.csv" \
    "${OUT_ROOT}/en_${out_suffix}_roberta_${backend}" "$K" -- \
    --input-mode "$input_mode" --model-name roberta-base \
    --max-length "$MAX_LEN" --epochs "$EPOCHS" --learning-rate "$LR" \
    --batch-size "$BATCH" --eval-batch-size "$EVAL_BATCH" --num-workers "$NUM_WORKERS" \
    --device cuda --fp16 --no-early-stopping

  "$RUNNER" "$TRAINER" "${index_prefix}_en.csv" \
    "${OUT_ROOT}/en_${out_suffix}_bertweet_${backend}" "$K" -- \
    --input-mode "$input_mode" --model-name vinai/bertweet-base \
    --max-length "$MAX_LEN" --epochs "$EPOCHS" --learning-rate "$LR" \
    --batch-size "$BERTWEET_BATCH" --gradient-accumulation-steps "$BERTWEET_GRAD_ACCUM" \
    --eval-batch-size "$BERTWEET_EVAL_BATCH" --num-workers "$NUM_WORKERS" \
    --device cuda --fp16 --no-early-stopping
}

run_ocr_backend() {
  local backend="$1" input_mode="$2" index_prefix="$3" out_suffix="$4"
  case "$LANG_FILTER" in
    tr) run_ocr_backend_tr "$backend" "$input_mode" "$index_prefix" "$out_suffix" ;;
    en) run_ocr_backend_en "$backend" "$input_mode" "$index_prefix" "$out_suffix" ;;
    all)
      run_ocr_backend_tr "$backend" "$input_mode" "$index_prefix" "$out_suffix"
      run_ocr_backend_en "$backend" "$input_mode" "$index_prefix" "$out_suffix"
      ;;
    *) echo "Unknown language filter: $LANG_FILTER (expected tr|en|all)" >&2; exit 2 ;;
  esac
}

run_ocr_stage() {
  local mode="$1"    # ocr | text_ocr
  local suffix="$2"  # ocr | text_ocr
  case "$OCR_BACKEND" in
    paddle)
      run_ocr_backend paddle "$mode" data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty "$suffix"
      ;;
    deepseek)
      run_ocr_backend deepseek "$mode" data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty "$suffix"
      ;;
    all)
      run_ocr_backend paddle "$mode" data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty "$suffix"
      run_ocr_backend deepseek "$mode" data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty "$suffix"
      ;;
    *)
      echo "Unknown OCR backend: $OCR_BACKEND (expected paddle|deepseek|all)" >&2
      exit 2
      ;;
  esac
}

case "$STAGE" in
  text)
    run_text_only
    ;;
  ocr)
    run_ocr_stage ocr ocr
    ;;
  text_ocr)
    run_ocr_stage text_ocr text_ocr
    ;;
  all)
    run_text_only
    run_ocr_stage ocr ocr
    run_ocr_stage text_ocr text_ocr
    ;;
  *)
    echo "Usage: $0 [text|ocr|text_ocr|all] [paddle|deepseek|all] [tr|en|all]" >&2
    exit 2
    ;;
esac
