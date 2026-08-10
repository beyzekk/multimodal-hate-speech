# Project Setup

End-to-end guide: fresh clone -> full 10-fold benchmark matrix. Every command
assumes the repository root as the working directory.

## 1. Get the code

```bash
git clone <this-repo-url>
cd hate-speech
```

## 2. Get the data

The dataset and tweet images are not redistributed in this repo (see
`.gitignore`: `dataset_v1/`, `dataset_v2/*.tsv`, `images/`) to keep it small
and because the data has its own citation/attribution terms. Download it from
the original authors' repository (see `dataset_v2/readme.md` for the full
citation):

```text
https://github.com/avaapm/hatespeech
```

Place the files so the local layout matches what the scripts expect:

```text
dataset_v1/Toraman22_hate_speech_v1.tsv   # optional, kept for provenance only -- no script reads it
dataset_v2/Toraman22_hate_speech_v2.tsv   # required -- dataset_v2/readme.md (schema, citation) is already tracked here
images/<tweet_id>_<n>.<ext>               # required for OCR/image experiments -- ~20k files
```

Only `dataset_v2` is used by the current pipeline.

## 3. Set up Python environments

Three separate virtual environments, kept apart because their dependencies
conflict with each other (details in `docs/PADDLEOCR_DOCKER.md` and
`docs/DEEPSEEK_OCR.md`):

```bash
# Main environment: data prep, model training, EasyOCR
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-models.txt
deactivate
```

```bash
# PaddleOCR CPU fallback. On NVIDIA Blackwell GPUs, prefer the official
# Docker image instead -- see docs/PADDLEOCR_DOCKER.md.
python3 -m venv .venv-paddle
source .venv-paddle/bin/activate
pip install -r requirements-paddle-cpu.txt
deactivate
```

```bash
# DeepSeek-OCR (optional, experimental). Needs a specific CUDA/Torch pin --
# see docs/DEEPSEEK_OCR.md before installing.
python3.12 -m venv .venv-deepseek-ocr
source .venv-deepseek-ocr/bin/activate
python -m pip install --upgrade pip
# install the Blackwell-compatible torch/torchvision build described in
# docs/DEEPSEEK_OCR.md first, then:
pip install -r requirements-deepseek-ocr.txt
deactivate
```

GPU sanity check (run inside `.venv`):

```bash
python - <<'PY'
import torch
print(torch.cuda.is_available())
print(torch.cuda.device_count())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
PY
```

## 4. Build the base dataset index

```bash
source .venv/bin/activate
python scripts/prepare_dataset.py --dataset v2 --verify-images
```

Quick test mode (small subset, fast pipeline smoke test):

```bash
python scripts/prepare_dataset.py --dataset v2 --subset-size 1000 --verify-images
```

Writes `data/processed/dataset_index_v2.csv` (plus stats/malformed/invalid-image logs).

## 5. Run OCR

PaddleOCR (preferred backend -- see `docs/PADDLEOCR_DOCKER.md` for the
Blackwell Docker path, or use `.venv-paddle` + `run_ocr.py --backend
paddleocr --device cpu` as a slower fallback):

```bash
./scripts/run_paddleocr_docker.sh data/processed/dataset_index_v2.csv
```

DeepSeek-OCR (optional -- see `docs/DEEPSEEK_OCR.md`):

```bash
source .venv-deepseek-ocr/bin/activate
python scripts/run_deepseek_ocr.py --index data/processed/dataset_index_v2.csv
deactivate
```

Each backend writes a new OCR-augmented index, e.g.
`data/processed/dataset_index_v2_paddleocr_docker.csv` /
`data/processed/dataset_index_v2_deepseek_ocr.csv`.

## 6. Build derived indexes

Run these for each OCR-augmented index produced in step 5 (examples below use
the PaddleOCR one; repeat for DeepSeek-OCR).

Language split:

```bash
source .venv/bin/activate
python scripts/create_language_indexes.py \
  data/processed/dataset_index_v2.csv \
  data/processed/dataset_index_v2_paddleocr_docker.csv
```

OCR-nonempty subset (rows with usable OCR text), then split by language:

```bash
python scripts/create_ocr_nonempty_index.py \
  data/processed/dataset_index_v2_paddleocr_docker.csv
python scripts/create_language_indexes.py \
  data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty.csv
```

Image-nonempty subset (rows with at least one readable image), then split by language:

```bash
python - <<'PY'
import json
import pandas as pd

src = "data/processed/dataset_index_v2_paddleocr_docker.csv"
dst = "data/processed/dataset_index_v2_paddleocr_docker_image_nonempty.csv"
df = pd.read_csv(src)
mask = df["image_paths"].fillna("[]").apply(lambda v: len(json.loads(v)) > 0)
df[mask].to_csv(dst, index=False)
print("wrote", dst)
PY
python scripts/create_language_indexes.py \
  data/processed/dataset_index_v2_paddleocr_docker_image_nonempty.csv
```

Image+OCR-nonempty subset (rows with both), then split by language:

```bash
python scripts/create_image_ocr_nonempty_index.py \
  data/processed/dataset_index_v2_paddleocr_docker.csv
python scripts/create_language_indexes.py \
  data/processed/dataset_index_v2_paddleocr_docker_image_ocr_nonempty.csv
```

## 7. Run the benchmark matrix (10-fold, seed=42)

`docs/KFOLD_PROTOCOL.md` has the full protocol and rationale (which stages
match Toraman et al. 2022's hyperparameters and which don't, and why). Short
version:

```bash
# One-time: assign fold IDs on the master index and propagate to every
# derived index built in step 6. See docs/KFOLD_PROTOCOL.md for the full
# --apply-to file list.
python scripts/make_kfold_column.py \
  --source data/processed/dataset_index_v2.csv \
  --k 10 --seed 42 \
  --apply-to data/processed/dataset_index_v2_en.csv data/processed/dataset_index_v2_tr.csv ...

# Text-only, OCR-only, text+OCR (paper-matched hyperparameters)
./scripts/run_kfold_text_stage.sh all all

# Image-only, text+image, text+OCR+image (project-specific architectures)
./scripts/run_kfold_multimodal_stage.sh all all
```

Both stage scripts skip any fold that already has a `test_metrics.json`, so
an interrupted run can simply be re-invoked. Check progress at any time:

```bash
python scripts/report_kfold_progress.py
```

Results land under `results/kfold/<experiment_name>/foldN/` plus an
aggregated `kfold_summary.md` per experiment (mean +/- std across folds).
