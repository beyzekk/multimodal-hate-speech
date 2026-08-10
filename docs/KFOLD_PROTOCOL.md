# 10-Fold Cross-Validation Protocol

This documents how to re-run the benchmark matrix under 10-fold
cross-validation (`k=10`, `seed=42`) instead of the single train/val/test
split used for the results in `results/language_specific_benchmark_summary.md`.

## Why

Toraman et al. 2022 (LREC), *"Large-Scale Hate Speech Detection with
Cross-Domain Transfer"* — the source of this dataset — reports 10-fold
cross-validation with weighted precision/recall/F1 (accuracy is deliberately
not reported, since the dataset is class-imbalanced). Our single-split
numbers are not directly comparable to that protocol, and some of our own
minority-class results (English `Hate`, as few as ~34 examples in some OCR
subsets) are unstable under a single split. 10-fold CV fixes both problems:
it gives a paper-comparable protocol for the text-only stages, and gives
every stage a mean ± std instead of one noisy number.

## Scope

| Stage | Trainer | Hyperparameters | Split | Matches paper? |
|---|---|---|---|---|
| Text-only | `train_text_classifier.py --no-early-stopping` | epochs=5, batch=32, lr=1e-5, max_len=128 | 90/10, no val (`--no-val`) | Yes |
| OCR-only | `train_text_classifier.py --no-early-stopping` | same as above | 90/10, no val | Yes (protocol only — the paper has no OCR stage) |
| Text+OCR | `train_text_classifier.py --no-early-stopping` | same as above | 90/10, no val | Yes (protocol only) |
| Image-only | `train_image_classifier.py` | unchanged from existing single-split runs (epochs=10, batch=32, lr=1e-3) | 80/10/10, val-based best checkpoint | No — no equivalent architecture in the paper |
| Text+Image | `train_text_image_classifier.py` | unchanged (gated fusion, epochs=3) | 80/10/10, val-based best checkpoint | No |
| Text+OCR+Image | `train_text_image_classifier.py` | unchanged (gated fusion, epochs=3) | 80/10/10, val-based best checkpoint | No |

The first three stages now match Toraman et al. 2022 (LREC) on every axis,
not just fold count and seed: **90% train / 10% test per fold, no
validation set, a fixed 5 epochs, and the final epoch's model is evaluated**
(no validation-based checkpoint selection). This is implemented via two
flags that `run_kfold_text_stage.sh` sets automatically:

- `KFOLD_NO_VAL=1` (env var, read by `run_kfold_experiment.sh`) → passes
  `--no-val` to `materialize_kfold_split.py`, which skips carving out a
  validation fold.
- `--no-early-stopping` (trainer flag, on every call in
  `run_kfold_text_stage.sh`) → `train_text_classifier.py` trains a fixed
  number of epochs and evaluates the model from the final epoch instead of
  picking the best epoch by validation macro F1.

The multimodal stages (image-only, text+image, text+OCR+image) keep the
project's own 80/10/10 + validation-based best-checkpoint convention, since
there is no paper protocol for those architectures to match in the first
place — only the 10-fold evaluation loop is new there.

For the first three stages, hyperparameters are matched to the paper so the
resulting weighted F1 is directly comparable to Table 5 of the LREC paper
and to the reference numbers in `dataset_v2/readme.md` (`bert-base-uncased`
EN: 0.940 weighted F1; `bert-base-turkish-uncased` TR: 0.910 weighted F1).
For the last three stages there is nothing in the paper to match against, so
existing architecture-specific hyperparameters are kept as-is — only the
evaluation protocol (10-fold instead of one split) changes.

## Step 1 — generate the fold assignment (run once)

Fold IDs are computed once on the master index (every tweet_id, both
languages) and then propagated by tweet_id lookup to every derived index, so
a given tweet sits in the same fold whether it's evaluated as text-only,
OCR-only, image-only, or fusion. This keeps cross-modality comparisons
paired at the tweet level.

```bash
source .venv/bin/activate

python scripts/make_kfold_column.py \
  --source data/processed/dataset_index_v2.csv \
  --k 10 --seed 42 \
  --assignment-output data/processed/kfold_assignment_v2.csv \
  --apply-to \
    data/processed/dataset_index_v2_en.csv \
    data/processed/dataset_index_v2_tr.csv \
    data/processed/dataset_index_v2_paddleocr_docker.csv \
    data/processed/dataset_index_v2_paddleocr_docker_en.csv \
    data/processed/dataset_index_v2_paddleocr_docker_tr.csv \
    data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty.csv \
    data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_en.csv \
    data/processed/dataset_index_v2_paddleocr_docker_ocr_nonempty_tr.csv \
    data/processed/dataset_index_v2_paddleocr_docker_image_nonempty.csv \
    data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_en.csv \
    data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_tr.csv \
    data/processed/dataset_index_v2_paddleocr_docker_image_ocr_nonempty.csv \
    data/processed/dataset_index_v2_paddleocr_docker_image_ocr_nonempty_en.csv \
    data/processed/dataset_index_v2_paddleocr_docker_image_ocr_nonempty_tr.csv \
    data/processed/dataset_index_v2_deepseek_ocr.csv \
    data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty.csv \
    data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty_en.csv \
    data/processed/dataset_index_v2_deepseek_ocr_ocr_nonempty_tr.csv \
    data/processed/dataset_index_v2_deepseek_ocr_image_ocr_nonempty.csv \
    data/processed/dataset_index_v2_deepseek_ocr_image_ocr_nonempty_en.csv \
    data/processed/dataset_index_v2_deepseek_ocr_image_ocr_nonempty_tr.csv
```

This is safe to re-run later (e.g. after regenerating an OCR index) as long
as `dataset_index_v2.csv` itself hasn't changed — the assignment is
deterministic for a fixed `(k, seed)`.

It also prints a per-language, per-fold row count and `Hate` count table —
check that no fold/language cell collapses to 0 before moving on. With the
current dataset (English `Hate` totals ranging ~34-1617 depending on subset,
Turkish `Hate` totals in the hundreds to low thousands) every fold should get
a non-trivial share.

## Step 2 — run the text-comparable stages (paper-matched)

```bash
./scripts/run_kfold_text_stage.sh text            # 7 models x 10 folds = 70 runs
./scripts/run_kfold_text_stage.sh ocr all          # 4 models x 2 backends x 10 = 80 runs
./scripts/run_kfold_text_stage.sh text_ocr all     # 4 models x 2 backends x 10 = 80 runs
# or just: ./scripts/run_kfold_text_stage.sh all all
```

## Step 3 — run the multimodal stages (own hyperparameters, 10-fold protocol only)

```bash
./scripts/run_kfold_multimodal_stage.sh image           # 8 models x 10 = 80 runs
./scripts/run_kfold_multimodal_stage.sh text_image       # 4 models x 10 = 40 runs
./scripts/run_kfold_multimodal_stage.sh text_ocr_image all  # 8 models x 10 = 80 runs
# or just: ./scripts/run_kfold_multimodal_stage.sh all all
```

## Compute scope

~430 individual training runs total (vs. ~39 single-split runs today), split
as text-comparable (230) + multimodal (200). Both orchestration scripts skip
any fold whose `test_metrics.json` already exists, so interrupted runs can
just be re-invoked. Recommended order given the scope: run Step 2 first
(directly paper-comparable, smaller/faster text-only models), then Step 3.

## Output layout

```
results/kfold/<experiment_name>/
  fold0/ ... fold9/          # each: config.json, test_metrics.json, test_predictions.csv, best_model/
  kfold_summary.json         # mean/std for accuracy, macro F1, weighted F1, per-class P/R/F1
  kfold_summary.md           # same, as a markdown table
```

`results/kfold/<experiment_name>/kfold_summary.md` is the number to quote in
a paper/report — report weighted F1 mean ± std (to match the LREC protocol)
alongside macro F1 mean ± std (to keep visibility on minority-class
`Hate` performance, which weighted F1 can mask).

## Sanity check

Before trusting the full matrix, it's worth running just
`tr_text_berturk_uncased` and `en_text_bert_uncased` from Step 2 first and
checking their weighted F1 lands close to `dataset_v2/readme.md`'s reference
numbers (TR 0.910, EN 0.940). Both scripts are exactly the same model names
used there, so a large discrepancy would flag a pipeline bug before the rest
of the (expensive) matrix is run.
