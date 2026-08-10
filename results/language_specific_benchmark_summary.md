# Language-Specific Benchmark Summary

Dataset: `Toraman22_hate_speech_v2`  
Task: 3-class hate speech detection (`Normal`, `Offensive`, `Hate`)  
Approach: Turkish and English are trained/evaluated separately.

## Dataset Splits

### Full Text Indexes

| Language | Index | Train | Val | Test | Total |
|---|---|---:|---:|---:|---:|
| Turkish | `data/processed/dataset_index_v2_tr.csv` | 48247 | 6031 | 6030 | 60308 |
| English | `data/processed/dataset_index_v2_en.csv` | 54872 | 6859 | 6860 | 68591 |

### Full Test Label Distribution

| Language | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Turkish | 3254 | 1493 | 1283 |
| English | 5414 | 1283 | 163 |

### OCR Subset Test Distribution

| Language | Index | Test N | Normal | Offensive | Hate |
|---|---|---:|---:|---:|---:|
| Turkish | `data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_tr.csv` | 492 | 329 | 82 | 81 |
| English | `data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_en.csv` | 328 | 277 | 47 | 4 |
| Turkish | `data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty_tr.csv` | 701 | 469 | 110 | 122 |
| English | `data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty_en.csv` | 413 | 347 | 61 | 5 |

### Image Subset Test Distribution

| Language | Index | Test N | Normal | Offensive | Hate |
|---|---|---:|---:|---:|---:|
| Turkish | `data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_tr.csv` | 719 | 484 | 111 | 124 |
| English | `data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_en.csv` | 426 | 359 | 62 | 5 |

## Planned Text Model Matrix

Each language should have at least two text-only models. The same text backbones can then be reused for OCR-only and text+OCR experiments.

| Language | Priority | Model | Output Dir | Reason |
|---|---:|---|---|---|
| Turkish | 1 | `dbmdz/bert-base-turkish-cased` | `results/tr_text_berturk` | Strong Turkish-specific BERT baseline |
| Turkish | 2 | `dbmdz/electra-base-turkish-cased-discriminator` | `results/tr_text_electra` | Different Turkish encoder family |
| Turkish | 3 | `dbmdz/bert-base-turkish-uncased` | `results/tr_text_berturk_uncased` | Turkish-specific uncased comparison |
| English | 1 | `roberta-base` | `results/en_text_roberta` | Strong general English baseline |
| English | 2 | `vinai/bertweet-base` | `results/en_text_bertweet` | Tweet-domain English encoder |
| English | 3 | `bert-base-uncased` | `results/en_text_bert_uncased` | Classic English BERT baseline |
| English | 4 | `microsoft/deberta-v3-base` | `results/en_text_deberta_v3` | Stronger modern English encoder |

Optional architecture-control runs:

| Language | Model | Output Dir | Note |
|---|---|---|---|
| Turkish | `xlm-roberta-base` | `results/tr_text_xlmr` | Cross-lingual architecture trained only on Turkish |
| English | `xlm-roberta-base` | `results/en_text_xlmr` | Cross-lingual architecture trained only on English |

## Overall Results

| Language | Model | Input | Index | Accuracy | Macro F1 | Weighted F1 | Status |
|---|---|---|---|---:|---:|---:|---|
| Turkish | BERTurk cased | text | `data/processed/dataset_index_v2_tr.csv` | 0.9035 | 0.8865 | 0.9030 | done |
| Turkish | Turkish ELECTRA | text | `data/processed/dataset_index_v2_tr.csv` | 0.9101 | 0.8957 | 0.9099 | done |
| Turkish | BERTurk uncased | text | `data/processed/dataset_index_v2_tr.csv` | TBD | TBD | TBD | optional |
| English | RoBERTa base | text | `data/processed/dataset_index_v2_en.csv` | 0.9431 | 0.8491 | 0.9435 | done |
| English | BERTweet base | text | `data/processed/dataset_index_v2_en.csv` | 0.9430 | 0.8485 | 0.9435 | done |
| English | BERT uncased | text | `data/processed/dataset_index_v2_en.csv` | TBD | TBD | TBD | optional |
| English | DeBERTa-v3 base | text | `data/processed/dataset_index_v2_en.csv` | TBD | TBD | TBD | optional |

## Turkish Text-Only Results

### BERTurk Cased

Run directory:

```text
results/tr_text_berturk
```

Training setup:

```text
model_name  : dbmdz/bert-base-turkish-cased
input_mode  : text
epochs      : 3
batch_size  : 16
max_length  : 160
device      : cuda
fp16        : true
```

Test metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.9035 |
| Macro F1 | 0.8865 |
| Weighted F1 | 0.9030 |

Per-class metrics:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9265 | 0.9567 | 0.9413 | 3254 |
| Offensive | 0.8359 | 0.8526 | 0.8442 | 1493 |
| Hate | 0.9259 | 0.8277 | 0.8741 | 1283 |

Confusion matrix:

| True \ Pred | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Normal | 3113 | 113 | 28 |
| Offensive | 163 | 1273 | 57 |
| Hate | 84 | 137 | 1062 |

Short interpretation:

BERTurk cased is a strong Turkish text-only baseline. `Normal` has the highest F1, but `Hate` is also strong because the Turkish split has enough `Hate` examples. The main errors are between `Hate` and `Offensive`, which is expected for this label space.

### Turkish ELECTRA

Run directory:

```text
results/tr_text_electra
```

Training setup:

```text
model_name  : dbmdz/electra-base-turkish-cased-discriminator
input_mode  : text
epochs      : 3
batch_size  : 16
max_length  : 160
device      : cuda
fp16        : true
```

Test metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.9101 |
| Macro F1 | 0.8957 |
| Weighted F1 | 0.9099 |

Per-class metrics:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9422 | 0.9462 | 0.9442 | 3254 |
| Offensive | 0.8606 | 0.8392 | 0.8498 | 1493 |
| Hate | 0.8851 | 0.9010 | 0.8930 | 1283 |

Confusion matrix:

| True \ Pred | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Normal | 3079 | 123 | 52 |
| Offensive | 142 | 1253 | 98 |
| Hate | 47 | 80 | 1156 |

Short interpretation:

Turkish ELECTRA is the best Turkish text-only model so far. It improves over BERTurk cased in accuracy, macro F1, weighted F1, and especially `Hate` F1. The main tradeoff is a small drop in `Normal` F1, while minority-class performance improves.

## English Text-Only Results

### RoBERTa Base

Run directory:

```text
results/en_text_roberta
```

Training setup:

```text
model_name  : roberta-base
input_mode  : text
epochs      : 3
batch_size  : 16
max_length  : 160
device      : cuda
fp16        : true
```

Test metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.9431 |
| Macro F1 | 0.8491 |
| Weighted F1 | 0.9435 |

Per-class metrics:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9739 | 0.9640 | 0.9689 | 5414 |
| Offensive | 0.8448 | 0.8870 | 0.8654 | 1283 |
| Hate | 0.7338 | 0.6933 | 0.7129 | 163 |

Confusion matrix:

| True \ Pred | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Normal | 5219 | 183 | 12 |
| Offensive | 116 | 1138 | 29 |
| Hate | 24 | 26 | 113 |

Short interpretation:

RoBERTa base is a strong English text-only baseline. Accuracy and weighted F1 are high because the English test set is dominated by `Normal` examples. Macro F1 is lower than weighted F1 because `Hate` has only 163 test examples, making minority-class performance more difficult and more sensitive to errors.

### BERTweet Base

Run directory:

```text
results/en_text_bertweet
```

Training setup:

```text
model_name  : vinai/bertweet-base
input_mode  : text
epochs      : 3
batch_size  : 4
gradient_accumulation_steps: 4
max_length  : 128
device      : cuda
fp16        : true
```

Test metrics:

| Metric | Value |
|---|---:|
| Accuracy | 0.9430 |
| Macro F1 | 0.8485 |
| Weighted F1 | 0.9435 |

Per-class metrics:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Normal | 0.9741 | 0.9640 | 0.9690 | 5414 |
| Offensive | 0.8481 | 0.8831 | 0.8652 | 1283 |
| Hate | 0.7048 | 0.7178 | 0.7112 | 163 |

Confusion matrix:

| True \ Pred | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Normal | 5219 | 176 | 19 |
| Offensive | 120 | 1133 | 30 |
| Hate | 19 | 27 | 117 |

Short interpretation:

BERTweet performs very similarly to RoBERTa base overall. RoBERTa has a slightly higher macro F1, while BERTweet has slightly higher `Hate` recall. Since the English `Hate` class is small, both models should be considered close rather than meaningfully separated from a single test split.

## Recommended Next Text-Only Runs

Turkish ELECTRA:

```bash
python scripts/train_text_classifier.py \
  --index data/processed/dataset_index_v2_tr.csv \
  --input-mode text \
  --model-name dbmdz/electra-base-turkish-cased-discriminator \
  --output-dir results/tr_text_electra \
  --epochs 3 \
  --batch-size 16 \
  --eval-batch-size 32 \
  --device cuda \
  --fp16
```

English BERTweet:

```bash
python scripts/train_text_classifier.py \
  --index data/processed/dataset_index_v2_en.csv \
  --input-mode text \
  --model-name vinai/bertweet-base \
  --output-dir results/en_text_bertweet \
  --max-length 128 \
  --epochs 3 \
  --batch-size 4 \
  --gradient-accumulation-steps 4 \
  --eval-batch-size 16 \
  --device cuda \
  --fp16
```

Optional Turkish uncased BERT:

```bash
python scripts/train_text_classifier.py \
  --index data/processed/dataset_index_v2_tr.csv \
  --input-mode text \
  --model-name dbmdz/bert-base-turkish-uncased \
  --output-dir results/tr_text_berturk_uncased \
  --epochs 3 \
  --batch-size 16 \
  --eval-batch-size 32 \
  --device cuda \
  --fp16
```

Optional English BERT:

```bash
python scripts/train_text_classifier.py \
  --index data/processed/dataset_index_v2_en.csv \
  --input-mode text \
  --model-name bert-base-uncased \
  --output-dir results/en_text_bert_uncased \
  --epochs 3 \
  --batch-size 16 \
  --eval-batch-size 32 \
  --device cuda \
  --fp16
```

English DeBERTa-v3:

```bash
python scripts/train_text_classifier.py \
  --index data/processed/dataset_index_v2_en.csv \
  --input-mode text \
  --model-name microsoft/deberta-v3-base \
  --output-dir results/en_text_deberta_v3 \
  --epochs 3 \
  --batch-size 16 \
  --eval-batch-size 32 \
  --device cuda \
  --fp16
```

## OCR and Text+OCR Plan

Use the best two text backbones per language and run the same inputs. PaddleOCR
is the primary OCR baseline. DeepSeek-OCR is an experimental OCR comparison.

| Language | Input | Index |
|---|---|---|
| Turkish | OCR only | `data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_tr.csv` |
| Turkish | text + OCR | `data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_tr.csv` |
| English | OCR only | `data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_en.csv` |
| English | text + OCR | `data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_en.csv` |

Important note:

The English OCR subsets contain only 4 PaddleOCR and 5 DeepSeek-OCR `Hate`
examples in their test splits. English OCR results should therefore be reported
with caution, especially macro F1 and `Hate` F1.

### OCR-Only Experiment Matrix

| OCR Backend | Language | Text Backbone | Index | Output Dir | Status |
|---|---|---|---|---|---|
| PaddleOCR | Turkish | BERTurk cased | `data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_tr.csv` | `results/tr_ocr_berturk_paddle` | done |
| PaddleOCR | Turkish | Turkish ELECTRA | `data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_tr.csv` | `results/tr_ocr_electra_paddle` | done |
| PaddleOCR | English | RoBERTa base | `data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_en.csv` | `results/en_ocr_roberta_paddle` | done |
| PaddleOCR | English | BERTweet base | `data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_en.csv` | `results/en_ocr_bertweet_paddle` | done |
| DeepSeek-OCR | Turkish | BERTurk cased | `data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty_tr.csv` | `results/tr_ocr_berturk_deepseek` | done |
| DeepSeek-OCR | Turkish | Turkish ELECTRA | `data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty_tr.csv` | `results/tr_ocr_electra_deepseek` | done |
| DeepSeek-OCR | English | RoBERTa base | `data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty_en.csv` | `results/en_ocr_roberta_deepseek` | done |
| DeepSeek-OCR | English | BERTweet base | `data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty_en.csv` | `results/en_ocr_bertweet_deepseek` | done |

### OCR-Only Results

| OCR Backend | Language | Backbone | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---:|---:|---:|
| PaddleOCR | Turkish | BERTurk cased | 0.6911 | 0.4238 | 0.6232 |
| PaddleOCR | Turkish | Turkish ELECTRA | 0.6911 | 0.4198 | 0.6190 |
| PaddleOCR | English | RoBERTa base | 0.8415 | 0.3864 | 0.8064 |
| PaddleOCR | English | BERTweet base | 0.8506 | 0.4201 | 0.8240 |
| DeepSeek-OCR | Turkish | BERTurk cased | 0.6847 | 0.3777 | 0.5969 |
| DeepSeek-OCR | Turkish | Turkish ELECTRA | 0.6847 | 0.3724 | 0.5927 |
| DeepSeek-OCR | English | RoBERTa base | 0.8523 | 0.3992 | 0.8134 |
| DeepSeek-OCR | English | BERTweet base | 0.8426 | 0.3868 | 0.8040 |

OCR-only per-class F1:

| OCR Backend | Language | Backbone | Normal | Offensive | Hate |
|---|---|---|---:|---:|---:|
| PaddleOCR | Turkish | BERTurk cased | 0.8195 | 0.3852 | 0.0667 |
| PaddleOCR | Turkish | Turkish ELECTRA | 0.8152 | 0.3971 | 0.0471 |
| DeepSeek-OCR | Turkish | BERTurk cased | 0.8149 | 0.2190 | 0.0993 |
| DeepSeek-OCR | Turkish | Turkish ELECTRA | 0.8139 | 0.2710 | 0.0323 |
| PaddleOCR | English | RoBERTa base | 0.9131 | 0.2462 | 0.0000 |
| PaddleOCR | English | BERTweet base | 0.9175 | 0.3429 | 0.0000 |
| DeepSeek-OCR | English | RoBERTa base | 0.9191 | 0.2785 | 0.0000 |
| DeepSeek-OCR | English | BERTweet base | 0.9135 | 0.2469 | 0.0000 |

The PaddleOCR-only models are weak on the minority classes. In particular,
Turkish `Hate` F1 is 0.0667 with BERTurk and 0.0471 with ELECTRA. Both English
models have 0.0 `Hate` F1, but the English OCR test subset contains only four
`Hate` examples, so that result is highly unstable.

DeepSeek-OCR produced nonempty text for more image tweets than PaddleOCR:
6819 versus 5012 Turkish examples and 3702 versus 2968 English examples. On
the backend-specific subsets, PaddleOCR has higher OCR-only macro F1 in both
Turkish runs. For English, PaddleOCR+BERTweet is the strongest OCR-only run at
0.4201 macro F1; all English OCR-only runs have 0.0 `Hate` F1.

### PaddleOCR-Only Commands

Turkish, BERTurk:

```bash
python scripts/train_text_classifier.py \
  --index data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_tr.csv \
  --input-mode ocr \
  --model-name dbmdz/bert-base-turkish-cased \
  --output-dir results/tr_ocr_berturk_paddle \
  --epochs 3 \
  --batch-size 16 \
  --eval-batch-size 32 \
  --device cuda \
  --fp16
```

Turkish, ELECTRA:

```bash
python scripts/train_text_classifier.py \
  --index data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_tr.csv \
  --input-mode ocr \
  --model-name dbmdz/electra-base-turkish-cased-discriminator \
  --output-dir results/tr_ocr_electra_paddle \
  --epochs 3 \
  --batch-size 16 \
  --eval-batch-size 32 \
  --device cuda \
  --fp16
```

English, RoBERTa:

```bash
python scripts/train_text_classifier.py \
  --index data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_en.csv \
  --input-mode ocr \
  --model-name roberta-base \
  --output-dir results/en_ocr_roberta_paddle \
  --epochs 3 \
  --batch-size 16 \
  --eval-batch-size 32 \
  --device cuda \
  --fp16
```

English, BERTweet:

```bash
python scripts/train_text_classifier.py \
  --index data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_en.csv \
  --input-mode ocr \
  --model-name vinai/bertweet-base \
  --output-dir results/en_ocr_bertweet_paddle \
  --max-length 128 \
  --epochs 3 \
  --batch-size 4 \
  --gradient-accumulation-steps 4 \
  --eval-batch-size 16 \
  --device cuda \
  --fp16
```

### DeepSeek-OCR Index Creation

DeepSeek-OCR should run in a separate environment. See:

```text
docs/DEEPSEEK_OCR.md
```

After creating the full DeepSeek-OCR index, split it by language:

```bash
python scripts/create_ocr_nonempty_index.py \
  data/processed/dataset_index_v2_deepseek_ocr.csv

python scripts/create_language_indexes.py \
  data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty.csv
```

### Text+OCR Experiment Matrix

| OCR Backend | Language | Backbone | Output Dir | Status |
|---|---|---|---|---|
| PaddleOCR | Turkish | BERTurk cased | `results/tr_text_ocr_berturk_paddle` | done |
| PaddleOCR | Turkish | Turkish ELECTRA | `results/tr_text_ocr_electra_paddle` | done |
| PaddleOCR | English | RoBERTa base | `results/en_text_ocr_roberta_paddle` | done |
| PaddleOCR | English | BERTweet base | `results/en_text_ocr_bertweet_paddle` | done |
| DeepSeek-OCR | Turkish | BERTurk cased | `results/tr_text_ocr_berturk_deepseek` | done |
| DeepSeek-OCR | Turkish | Turkish ELECTRA | `results/tr_text_ocr_electra_deepseek` | done |
| DeepSeek-OCR | English | RoBERTa base | `results/en_text_ocr_roberta_deepseek` | done |
| DeepSeek-OCR | English | BERTweet base | `results/en_text_ocr_bertweet_deepseek` | done |

### Text+OCR Results

| OCR Backend | Language | Backbone | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---:|---:|---:|
| PaddleOCR | Turkish | BERTurk cased | 0.9167 | 0.8641 | 0.9145 |
| PaddleOCR | Turkish | Turkish ELECTRA | 0.9167 | 0.8669 | 0.9151 |
| DeepSeek-OCR | Turkish | BERTurk cased | 0.9058 | 0.8457 | 0.9047 |
| DeepSeek-OCR | Turkish | Turkish ELECTRA | 0.8959 | 0.8340 | 0.8937 |
| PaddleOCR | English | RoBERTa base | 0.9207 | 0.5729 | 0.9192 |
| PaddleOCR | English | BERTweet base | 0.9268 | 0.5781 | 0.9230 |
| DeepSeek-OCR | English | RoBERTa base | 0.9249 | 0.5796 | 0.9229 |
| DeepSeek-OCR | English | BERTweet base | 0.9177 | 0.5692 | 0.9154 |

Text+OCR per-class F1:

| OCR Backend | Language | Backbone | Normal | Offensive | Hate |
|---|---|---|---:|---:|---:|
| PaddleOCR | Turkish | BERTurk cased | 0.9644 | 0.7901 | 0.8378 |
| PaddleOCR | Turkish | Turkish ELECTRA | 0.9627 | 0.8000 | 0.8378 |
| DeepSeek-OCR | Turkish | BERTurk cased | 0.9630 | 0.7926 | 0.7815 |
| DeepSeek-OCR | Turkish | Turkish ELECTRA | 0.9517 | 0.7488 | 0.8016 |
| PaddleOCR | English | RoBERTa base | 0.9596 | 0.7593 | 0.0000 |
| PaddleOCR | English | BERTweet base | 0.9619 | 0.7723 | 0.0000 |
| DeepSeek-OCR | English | RoBERTa base | 0.9619 | 0.7770 | 0.0000 |
| DeepSeek-OCR | English | BERTweet base | 0.9577 | 0.7500 | 0.0000 |

Adding tweet text to OCR substantially improves every backend/backbone pair.
The best Turkish text+OCR result is PaddleOCR+ELECTRA with 0.8669 macro F1.
The English results are close: DeepSeek-OCR+RoBERTa has the highest macro F1
at 0.5796, while PaddleOCR+BERTweet has the highest accuracy at 0.9268. All
four English text+OCR runs still have 0.0 `Hate` F1 because their test subsets
contain only four or five `Hate` examples.

### OCR Coverage and Cohort Overlap

| Language | Paddle Nonempty | DeepSeek Nonempty | Intersection | Paddle/DeepSeek Test Intersection |
|---|---:|---:|---:|---:|
| Turkish | 5012 | 6819 | 4980 | 491 |
| English | 2968 | 3702 | 2943 | 326 |

DeepSeek-OCR has substantially higher nonempty OCR coverage. However, the
backend-specific test sets are not identical. Of the common test examples,
Turkish has 328 `Normal`, 82 `Offensive`, and 81 `Hate`; English has 275
`Normal`, 47 `Offensive`, and 4 `Hate` examples.

Run all OCR-only and text+OCR classifiers after both OCR indexes exist:

```bash
./scripts/run_language_ocr_baselines.sh all
```

The runner skips any output directory that already contains
`test_metrics.json`. Use `paddle` or `deepseek` instead of `all` to run only one
OCR backend.

Comparison protocol note: backend-specific nonempty indexes can contain
different tweets. Report these mirrored experiments as backend-specific
results. For a strict PaddleOCR versus DeepSeek-OCR comparison, also evaluate
both on the intersection of tweet IDs for which both backends produced
nonempty OCR text.

## Image and Fusion Plan

Use image subset indexes:

```text
data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_tr.csv
data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_en.csv
```

Recommended fusion order:

| Step | Turkish | English |
|---|---|---|
| 1 | text-only on image subset | text-only on image subset |
| 2 | best image-only encoder | best image-only encoder |
| 3 | text + image fusion | text + image fusion |
| 4 | text + OCR + image fusion | text + OCR + image fusion |

Important note:

The English image subset has only 5 `Hate` examples in the test split, so English image/fusion `Hate` metrics will be unstable. Turkish image/fusion analysis is statistically more informative for the `Hate` class.

## Image-Only Results

Setup:

```text
input        : image only
classifier   : frozen image encoder + linear classifier
epochs       : 10
batch_size   : 32
eval_batch   : 64
max_images   : 4 per tweet, mean-pooled
device       : cuda
fp16         : true
```

### Image-Only Experiment Matrix

| Language | Encoder | Model | Output Dir | Status |
|---|---|---|---|---|
| Turkish | torchvision | ResNet50 | `results/tr_image_resnet50` | done |
| Turkish | torchvision | EfficientNet-B0 | `results/tr_image_efficientnet_b0` | done |
| Turkish | timm | ConvNeXt Tiny | `results/tr_image_convnext_tiny` | done |
| Turkish | OpenCLIP | ViT-B/32 | `results/tr_image_clip_vitb32` | done |
| English | torchvision | ResNet50 | `results/en_image_resnet50` | done |
| English | torchvision | EfficientNet-B0 | `results/en_image_efficientnet_b0` | done |
| English | timm | ConvNeXt Tiny | `results/en_image_convnext_tiny` | done |
| English | OpenCLIP | ViT-B/32 | `results/en_image_clip_vitb32` | done |

### Image-Only Overall Metrics

| Language | Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| Turkish | ResNet50 | 0.6732 | 0.2682 | 0.5417 |
| Turkish | EfficientNet-B0 | 0.6718 | 0.3042 | 0.5566 |
| Turkish | ConvNeXt Tiny | 0.6787 | 0.3073 | 0.5610 |
| Turkish | OpenCLIP ViT-B/32 | 0.6745 | 0.2744 | 0.5449 |
| English | ResNet50 | 0.8427 | 0.3049 | 0.7708 |
| English | EfficientNet-B0 | 0.8357 | 0.3229 | 0.7755 |
| English | ConvNeXt Tiny | 0.8404 | 0.3044 | 0.7696 |
| English | OpenCLIP ViT-B/32 | 0.8427 | 0.3049 | 0.7708 |

Image-only per-class F1:

| Language | Model | Normal | Offensive | Hate |
|---|---|---:|---:|---:|
| Turkish | ResNet50 | 0.8047 | 0.0000 | 0.0000 |
| Turkish | EfficientNet-B0 | 0.8013 | 0.1111 | 0.0000 |
| Turkish | ConvNeXt Tiny | 0.8070 | 0.1148 | 0.0000 |
| Turkish | OpenCLIP ViT-B/32 | 0.8053 | 0.0179 | 0.0000 |
| English | ResNet50 | 0.9146 | 0.0000 | 0.0000 |
| English | EfficientNet-B0 | 0.9100 | 0.0588 | 0.0000 |
| English | ConvNeXt Tiny | 0.9133 | 0.0000 | 0.0000 |
| English | OpenCLIP ViT-B/32 | 0.9146 | 0.0000 | 0.0000 |

Short interpretation:

Image-only is much weaker than text-only and text+OCR. The high English
accuracy is mostly caused by the class distribution: 359 of 426 English image
test examples are `Normal`. Macro F1 shows the real picture more clearly.
Turkish ConvNeXt Tiny is the best Turkish image-only run at 0.3073 macro F1.
English EfficientNet-B0 is the best English image-only run at 0.3229 macro F1.
All image-only runs have 0.0 `Hate` F1, so the current frozen-image setup does
not learn a useful visual signal for the `Hate` class.

## Text+Image Fusion Plan

Setup:

```text
input text     : tweet text
input image    : up to 4 tweet images, image features mean-pooled
text encoder   : fine-tuned
image encoder  : frozen
fusion         : gated text/image feature fusion
classifier     : MLP over fused representation
class weights  : balanced
```

The first fusion round uses the best language-specific text backbones and the
stronger image encoders from the image-only round. This is a practical
late-fusion baseline: it avoids overfitting the image encoder on the small
image subset while still allowing the text encoder and fusion head to adapt.

### Text+Image Fusion Matrix

| Language | Text Backbone | Image Encoder | Fusion | Output Dir | Accuracy | Macro F1 | Weighted F1 | Status |
|---|---|---|---|---|---:|---:|---:|---|
| Turkish | Turkish ELECTRA | ConvNeXt Tiny | gated | `results/tr_text_image_electra_convnext_gated` | 0.8985 | 0.8397 | 0.8985 | done |
| Turkish | BERTurk cased | OpenCLIP ViT-B/32 | gated | `results/tr_text_image_berturk_clip_gated` | 0.9096 | 0.8562 | 0.9099 | done |
| English | RoBERTa base | EfficientNet-B0 | gated | `results/en_text_image_roberta_efficientnet_gated` | 0.9108 | 0.5681 | 0.9122 | done |
| English | BERTweet base | OpenCLIP ViT-B/32 | gated | `results/en_text_image_bertweet_clip_gated` | 0.9085 | 0.6738 | 0.9118 | done |

Run all first-round text+image fusion experiments:

```bash
source .venv/bin/activate
./scripts/run_language_text_image_fusion.sh
```

The runner skips any output directory that already contains
`test_metrics.json`.

Implementation note:

The fusion script is:

```text
scripts/train_text_image_classifier.py
```

It supports `concat` and `gated` fusion. The first round uses `gated` because
image-only results are weak, so the model should be able to down-weight visual
features when they are uninformative.

Text+image per-class F1:

| Language | Text Backbone | Image Encoder | Normal | Offensive | Hate |
|---|---|---|---:|---:|---:|
| Turkish | Turkish ELECTRA | ConvNeXt Tiny | 0.9545 | 0.7692 | 0.7952 |
| Turkish | BERTurk cased | OpenCLIP ViT-B/32 | 0.9617 | 0.8052 | 0.8017 |
| English | RoBERTa base | EfficientNet-B0 | 0.9527 | 0.7517 | 0.0000 |
| English | BERTweet base | OpenCLIP ViT-B/32 | 0.9498 | 0.7383 | 0.3333 |

Text+image confusion matrices:

Turkish ELECTRA + ConvNeXt Tiny:

| True \ Pred | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Normal | 462 | 11 | 11 |
| Offensive | 11 | 85 | 15 |
| Hate | 11 | 14 | 99 |

Turkish BERTurk cased + OpenCLIP ViT-B/32:

| True \ Pred | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Normal | 464 | 9 | 11 |
| Offensive | 8 | 93 | 10 |
| Hate | 9 | 18 | 97 |

English RoBERTa base + EfficientNet-B0:

| True \ Pred | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Normal | 332 | 26 | 1 |
| Offensive | 6 | 56 | 0 |
| Hate | 0 | 5 | 0 |

English BERTweet base + OpenCLIP ViT-B/32:

| True \ Pred | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Normal | 331 | 28 | 0 |
| Offensive | 7 | 55 | 0 |
| Hate | 0 | 4 | 1 |

Short interpretation:

Text+image fusion is much stronger than image-only. The strongest Turkish
fusion model is BERTurk cased + OpenCLIP ViT-B/32 with 0.8562 macro F1. The
strongest English fusion model is BERTweet base + OpenCLIP ViT-B/32 with
0.6738 macro F1. It is also the only English image-subset model so far that
correctly predicts any `Hate` example, but the English image test set contains
only 5 `Hate` examples, so this result should be treated cautiously.

Next control experiment:

Run text-only models on the same image subset indexes. This is needed to
measure whether text+image improves over text alone on exactly the same
examples.

## Text-Only on Image Subset Results

These runs use the same tweet examples as the text+image experiments, but only
the tweet text is provided to the classifier. This is the correct control for
measuring the added value of the image modality.

| Language | Backbone | Index | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---:|---:|---:|
| Turkish | Turkish ELECTRA | `data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_tr.csv` | 0.8957 | 0.8283 | 0.8938 |
| Turkish | BERTurk cased | `data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_tr.csv` | 0.9068 | 0.8517 | 0.9058 |
| English | RoBERTa base | `data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_en.csv` | 0.9178 | 0.5698 | 0.9163 |
| English | BERTweet base | `data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_en.csv` | 0.9085 | 0.5597 | 0.9079 |

Text-only image-subset per-class F1:

| Language | Backbone | Normal | Offensive | Hate |
|---|---|---:|---:|---:|
| Turkish | Turkish ELECTRA | 0.9563 | 0.7489 | 0.7797 |
| Turkish | BERTurk cased | 0.9580 | 0.8019 | 0.7952 |
| English | RoBERTa base | 0.9575 | 0.7518 | 0.0000 |
| English | BERTweet base | 0.9517 | 0.7273 | 0.0000 |

### Text-Only vs Text+Image on Image Subset

| Language | Text Backbone | Image Encoder | Text-Only Macro F1 | Text+Image Macro F1 | Delta |
|---|---|---|---:|---:|---:|
| Turkish | Turkish ELECTRA | ConvNeXt Tiny | 0.8283 | 0.8397 | +0.0114 |
| Turkish | BERTurk cased | OpenCLIP ViT-B/32 | 0.8517 | 0.8562 | +0.0045 |
| English | RoBERTa base | EfficientNet-B0 | 0.5698 | 0.5681 | -0.0016 |
| English | BERTweet base | OpenCLIP ViT-B/32 | 0.5597 | 0.6738 | +0.1141 |

Short interpretation:

The image modality provides a small positive gain for both Turkish fusion
runs. The strongest Turkish control is BERTurk text-only on the image subset
with 0.8517 macro F1, and BERTurk + OpenCLIP improves it to 0.8562. For
English, RoBERTa + EfficientNet is essentially tied with text-only. BERTweet +
OpenCLIP shows a large macro F1 increase because it correctly predicts 1 of 5
`Hate` examples, while text-only BERTweet predicts none. This is promising, but
the English `Hate` test support is too small for a strong claim.

## Text+OCR+Image Fusion Plan

This is the final multimodal setting. Each example has tweet text, nonempty OCR
text, and at least one readable tweet image.

New indexes:

| OCR Backend | Language | Index | Test N | Normal | Offensive | Hate |
|---|---|---|---:|---:|---:|---:|
| PaddleOCR | Turkish | `data/processed/dataset_index_v2_paddleocr_docker_image_ocr_nonempty_tr.csv` | 492 | 329 | 82 | 81 |
| PaddleOCR | English | `data/processed/dataset_index_v2_paddleocr_docker_image_ocr_nonempty_en.csv` | 328 | 277 | 47 | 4 |
| DeepSeek-OCR | Turkish | `data/processed/dataset_index_v2_deepseek_ocr_image_ocr_nonempty_tr.csv` | 701 | 469 | 110 | 122 |
| DeepSeek-OCR | English | `data/processed/dataset_index_v2_deepseek_ocr_image_ocr_nonempty_en.csv` | 413 | 347 | 61 | 5 |

Setup:

```text
input text     : tweet text + OCR text
input image    : up to 4 tweet images, image features mean-pooled
text encoder   : fine-tuned
image encoder  : frozen
fusion         : gated text/OCR/image feature fusion
classifier     : MLP over fused representation
class weights  : balanced
```

### Text+OCR+Image Fusion Matrix

| OCR Backend | Language | Text Backbone | Image Encoder | Fusion | Output Dir | Accuracy | Macro F1 | Weighted F1 | Status |
|---|---|---|---|---|---|---:|---:|---:|---|
| PaddleOCR | Turkish | Turkish ELECTRA | ConvNeXt Tiny | gated | `results/tr_text_ocr_image_electra_convnext_paddle_gated` | 0.8943 | 0.8262 | 0.8925 | done |
| PaddleOCR | Turkish | BERTurk cased | OpenCLIP ViT-B/32 | gated | `results/tr_text_ocr_image_berturk_clip_paddle_gated` | 0.9146 | 0.8629 | 0.9143 | done |
| PaddleOCR | English | RoBERTa base | EfficientNet-B0 | gated | `results/en_text_ocr_image_roberta_efficientnet_paddle_gated` | 0.8933 | 0.5521 | 0.8953 | done |
| PaddleOCR | English | BERTweet base | OpenCLIP ViT-B/32 | gated | `results/en_text_ocr_image_bertweet_clip_paddle_gated` | 0.9146 | 0.5671 | 0.9139 | done |
| DeepSeek-OCR | Turkish | Turkish ELECTRA | ConvNeXt Tiny | gated | `results/tr_text_ocr_image_electra_convnext_deepseek_gated` | 0.9001 | 0.8411 | 0.8989 | done |
| DeepSeek-OCR | Turkish | BERTurk cased | OpenCLIP ViT-B/32 | gated | `results/tr_text_ocr_image_berturk_clip_deepseek_gated` | 0.9001 | 0.8415 | 0.9009 | done |
| DeepSeek-OCR | English | RoBERTa base | EfficientNet-B0 | gated | `results/en_text_ocr_image_roberta_efficientnet_deepseek_gated` | 0.8983 | 0.5573 | 0.9010 | done |
| DeepSeek-OCR | English | BERTweet base | OpenCLIP ViT-B/32 | gated | `results/en_text_ocr_image_bertweet_clip_deepseek_gated` | 0.9177 | 0.5767 | 0.9181 | done |

Run all final multimodal experiments:

```bash
source .venv/bin/activate
./scripts/run_language_text_ocr_image_fusion.sh all
```

Use `paddle` or `deepseek` instead of `all` to run only one OCR backend. The
runner skips any output directory that already contains `test_metrics.json`.

Protocol note:

PaddleOCR and DeepSeek-OCR have different OCR coverage, so backend-specific
text+OCR+image results are not evaluated on identical cohorts. For a strict
OCR-backend comparison, evaluate both OCR backends on the intersection of tweet
IDs where both produced nonempty OCR text.

Text+OCR+image per-class F1:

| OCR Backend | Language | Text Backbone | Image Encoder | Normal | Offensive | Hate |
|---|---|---|---|---:|---:|---:|
| PaddleOCR | Turkish | Turkish ELECTRA | ConvNeXt Tiny | 0.9581 | 0.7362 | 0.7843 |
| PaddleOCR | Turkish | BERTurk cased | OpenCLIP ViT-B/32 | 0.9652 | 0.7976 | 0.8258 |
| PaddleOCR | English | RoBERTa base | EfficientNet-B0 | 0.9383 | 0.7179 | 0.0000 |
| PaddleOCR | English | BERTweet base | OpenCLIP ViT-B/32 | 0.9557 | 0.7455 | 0.0000 |
| DeepSeek-OCR | Turkish | Turkish ELECTRA | ConvNeXt Tiny | 0.9557 | 0.7788 | 0.7886 |
| DeepSeek-OCR | Turkish | BERTurk cased | OpenCLIP ViT-B/32 | 0.9592 | 0.7768 | 0.7886 |
| DeepSeek-OCR | English | RoBERTa base | EfficientNet-B0 | 0.9445 | 0.7273 | 0.0000 |
| DeepSeek-OCR | English | BERTweet base | OpenCLIP ViT-B/32 | 0.9568 | 0.7733 | 0.0000 |

Text+OCR+image confusion matrices:

PaddleOCR Turkish BERTurk cased + OpenCLIP ViT-B/32:

| True \ Pred | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Normal | 319 | 8 | 2 |
| Offensive | 7 | 67 | 8 |
| Hate | 6 | 11 | 64 |

DeepSeek-OCR Turkish BERTurk cased + OpenCLIP ViT-B/32:

| True \ Pred | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Normal | 447 | 9 | 13 |
| Offensive | 9 | 87 | 14 |
| Hate | 7 | 18 | 97 |

PaddleOCR English BERTweet base + OpenCLIP ViT-B/32:

| True \ Pred | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Normal | 259 | 18 | 0 |
| Offensive | 6 | 41 | 0 |
| Hate | 0 | 4 | 0 |

DeepSeek-OCR English BERTweet base + OpenCLIP ViT-B/32:

| True \ Pred | Normal | Offensive | Hate |
|---|---:|---:|---:|
| Normal | 321 | 26 | 0 |
| Offensive | 3 | 58 | 0 |
| Hate | 0 | 5 | 0 |

Short interpretation:

The strongest final multimodal result is PaddleOCR + BERTurk cased +
OpenCLIP ViT-B/32 for Turkish, with 0.8629 macro F1. This is very close to the
best Turkish text+OCR result on the PaddleOCR OCR subset, which was
PaddleOCR + ELECTRA at 0.8669 macro F1. Adding image features does not clearly
improve over the best text+OCR run, but the cohorts and backbones differ.

For English, the strongest final multimodal result is DeepSeek-OCR + BERTweet
base + OpenCLIP ViT-B/32 with 0.5767 macro F1. This is close to the best
English text+OCR result, DeepSeek-OCR + RoBERTa at 0.5796 macro F1. All
English final multimodal runs still have 0.0 `Hate` F1 because the English
image+OCR test subsets contain only 4 or 5 `Hate` examples and all of them are
predicted as `Offensive` or `Normal`.
