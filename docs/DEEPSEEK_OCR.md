# DeepSeek-OCR

DeepSeek-OCR is experimental for this project. Keep it outside the main
`.venv`, because the official setup uses a specific CUDA/Torch/flash-attn stack
that can conflict with the training and PaddleOCR environments.

Official references:

```text
https://github.com/deepseek-ai/DeepSeek-OCR
https://huggingface.co/deepseek-ai/DeepSeek-OCR
```

The official GitHub README states that the reference environment uses
CUDA 11.8 and Torch 2.6.0, and shows both vLLM and Transformers inference.
For this repo, start with the Transformers path because it is easier to adapt
to our CSV index format.

## Separate Environment

Do not run this script while the prompt starts with `(.venv)`. That is the
main training environment and its newer Transformers version is incompatible
with the official DeepSeek-OCR remote model code.

This machine uses an NVIDIA Blackwell GPU and already has a working CUDA 13
Torch build in the main environment. Create a separate venv and install the
same Blackwell-compatible Torch/Torchvision versions there, then install the
DeepSeek-specific pinned packages:

```bash
deactivate 2>/dev/null || true
cd ~/Desktop/hate-speech
python3.12 -m venv .venv-deepseek-ocr
source .venv-deepseek-ocr/bin/activate

python -m pip install --upgrade pip
python -m pip install torch==2.12.0 torchvision==0.27.0 \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements-deepseek-ocr.txt
```

Verify the environment before downloading the model:

```bash
python - <<'PY'
import torch, transformers
print("torch:", torch.__version__)
print("CUDA:", torch.version.cuda, torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("transformers:", transformers.__version__)
PY
```

The expected Transformers version is exactly `4.46.3`. The official reference
uses Torch 2.6.0 with CUDA 11.8, but that old CUDA build is not appropriate for
this Blackwell GPU. Flash Attention is optional for the first smoke test; start
with eager attention to avoid compiling it against the CUDA 13 stack.

If you later want to test Flash Attention, install a version compatible with
the active Torch/CUDA stack. Do not install it into the main `.venv`.

Cloning the official repository is not required by our runner. If needed for
reference, clone it without installing its requirements over this environment:

```bash
git clone https://github.com/deepseek-ai/DeepSeek-OCR.git ~/Desktop/DeepSeek-OCR
```

Then return to this project:

```bash
cd ~/Desktop/hate-speech
```

## Smoke Test

Start with a tiny limit. DeepSeek-OCR may require more GPU memory than
PaddleOCR on this machine.

```bash
python scripts/run_deepseek_ocr.py \
  --index data/processed/dataset_index_v2.csv \
  --output data/processed/dataset_index_v2_deepseek_ocr_limit5.csv \
  --limit 5 \
  --device cuda \
  --dtype bfloat16 \
  --attn-implementation eager \
  --base-size 512 \
  --image-size 512 \
  --max-new-tokens 512
```

`sdpa` is not supported by the pinned DeepSeek-OCR remote model code. After a
successful eager smoke test, use `flash_attention_2` only if Flash Attention is
installed and compatible with the active Torch/CUDA build.

The runner caps the model's hard-coded 8192-token generation limit at 512
tokens. This prevents long hallucination loops on short social-media images.

## Full OCR Run

First ensure that other GPU jobs are stopped. Then run the full OCR pass in the
DeepSeek-specific environment:

```bash
source .venv-deepseek-ocr/bin/activate

python scripts/run_deepseek_ocr.py \
  --index data/processed/dataset_index_v2.csv \
  --output data/processed/dataset_index_v2_deepseek_ocr.csv \
  --device cuda \
  --dtype bfloat16 \
  --attn-implementation eager \
  --base-size 512 \
  --image-size 512 \
  --max-new-tokens 512
```

The script writes per-image cache files under:

```text
data/cache/ocr/deepseek_ocr
```

The per-image cache makes the run resumable. If it is interrupted, execute the
same command again without `--refresh-cache`. Cached entries are reused only
when their prompt, image sizes, crop mode, and token limit match the current
run.

After the full CSV is created, keep only rows where DeepSeek-OCR produced
non-empty text, then generate language-specific indexes:

```bash
python scripts/create_ocr_nonempty_index.py \
  data/processed/dataset_index_v2_deepseek_ocr.csv

python scripts/create_language_indexes.py \
  data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty.csv
```

Return to the main training environment for the classifiers:

```bash
deactivate
source .venv/bin/activate
./scripts/run_language_ocr_baselines.sh deepseek
```

Expected outputs:

```text
data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty_tr.csv
data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty_en.csv
```

## OCR-Only Classifier Runs

Turkish:

```bash
python scripts/train_text_classifier.py \
  --index data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty_tr.csv \
  --input-mode ocr \
  --model-name dbmdz/electra-base-turkish-cased-discriminator \
  --output-dir results/tr_ocr_electra_deepseek \
  --epochs 3 \
  --batch-size 16 \
  --eval-batch-size 32 \
  --device cuda \
  --fp16
```

English:

```bash
python scripts/train_text_classifier.py \
  --index data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty_en.csv \
  --input-mode ocr \
  --model-name roberta-base \
  --output-dir results/en_ocr_roberta_deepseek \
  --epochs 3 \
  --batch-size 16 \
  --eval-batch-size 32 \
  --device cuda \
  --fp16
```

## Notes

DeepSeek-OCR is an LLM/VLM-style OCR model, so it may hallucinate more than
pipeline OCR engines. PaddleOCR remains the primary OCR baseline; DeepSeek-OCR
should be treated as an experimental OCR comparison.
