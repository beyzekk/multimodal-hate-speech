# PaddleOCR Docker on NVIDIA Blackwell

The local Python environment is kept for PyTorch/EasyOCR/training. PaddleOCR GPU should run in the official Blackwell Docker image to avoid CUDA package conflicts.

Official PaddleOCR Blackwell image:

```text
ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddleocr-vl:latest-nvidia-gpu-sm120
```

The PaddleOCR documentation recommends Docker for Blackwell GPUs and requires Docker `>=19.03`, NVIDIA GPU access, and a driver supporting CUDA 12.9 or newer.

## Prerequisites

Check GPU access from the host:

```bash
nvidia-smi
```

Check Docker GPU passthrough:

```bash
docker run --rm --gpus all nvidia/cuda:13.0.0-base-ubuntu24.04 nvidia-smi
```

Pull the official image:

```bash
docker pull ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddleocr-vl:latest-nvidia-gpu-sm120
```

## Run Our OCR Script

From the repository root:

```bash
chmod +x scripts/run_paddleocr_docker.sh
./scripts/run_paddleocr_docker.sh data/processed/dataset_index_v2.csv
```

Quick smoke test:

```bash
OCR_LIMIT=5 ./scripts/run_paddleocr_docker.sh data/processed/dataset_index_v2.csv
```

Custom output:

```bash
OCR_OUTPUT=data/processed/dataset_index_v2_paddleocr_docker.csv \
  ./scripts/run_paddleocr_docker.sh data/processed/dataset_index_v2.csv
```

The wrapper mounts this repo to `/workspace`, keeps Paddle model cache under:

```text
data/cache/ocr_models/paddleocr-docker
```

and writes OCR JSON cache under:

```text
data/cache/ocr/paddleocr
```

## Direct Docker Command

```bash
docker run \
  --rm \
  -it \
  --gpus all \
  --network host \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e PADDLE_PDX_CACHE_HOME=/workspace/data/cache/ocr_models/paddleocr-docker \
  -e PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT=False \
  -v "$PWD":/workspace \
  -w /workspace \
  ccr-2vdh3abv-pub.cnc.bj.baidubce.com/paddlepaddle/paddleocr-vl:latest-nvidia-gpu-sm120 \
  python scripts/run_ocr.py \
    --index data/processed/dataset_index_v2.csv \
    --backend paddleocr \
    --device cuda
```

If permission problems occur, rerun without `--user "$(id -u):$(id -g)"`, then fix ownership after:

```bash
sudo chown -R "$USER:$USER" data/cache data/processed
```
