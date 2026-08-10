#!/usr/bin/env bash
set -euo pipefail

IMAGE="${PADDLEOCR_DOCKER_IMAGE:-ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddleocr-vl:latest-nvidia-gpu-sm120}"
INDEX="${1:-data/processed/dataset_index_v2.csv}"
LIMIT="${OCR_LIMIT:-}"
OUTPUT="${OCR_OUTPUT:-}"
HOST_UID="${SUDO_UID:-$(id -u)}"
HOST_GID="${SUDO_GID:-$(id -g)}"

mkdir -p \
  data/cache/ocr/paddleocr \
  data/cache/ocr_models/paddleocr-docker \
  data/processed

if [[ "$(id -u)" == "0" ]]; then
  chown -R "${HOST_UID}:${HOST_GID}" \
    data/cache/ocr/paddleocr \
    data/cache/ocr_models/paddleocr-docker \
    data/processed
fi

ARGS=(
  --index "$INDEX"
  --backend paddleocr
  --device cuda
)

if [[ -n "$LIMIT" ]]; then
  ARGS+=(--limit "$LIMIT")
fi

if [[ -z "$OUTPUT" && -n "$LIMIT" ]]; then
  OUTPUT="data/processed/dataset_index_v2_paddleocr_docker_limit${LIMIT}.csv"
elif [[ -z "$OUTPUT" ]]; then
  OUTPUT="data/processed/dataset_index_v2_paddleocr_docker.csv"
fi

if [[ -n "$OUTPUT" ]]; then
  ARGS+=(--output "$OUTPUT")
fi

docker run \
  --rm \
  -it \
  --gpus all \
  --network host \
  --user "${HOST_UID}:${HOST_GID}" \
  -e HOME=/tmp \
  -e PADDLE_PDX_CACHE_HOME=/workspace/data/cache/ocr_models/paddleocr-docker \
  -e PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=False \
  -v "$PWD":/workspace \
  -w /workspace \
  "$IMAGE" \
  python scripts/run_ocr.py "${ARGS[@]}"
