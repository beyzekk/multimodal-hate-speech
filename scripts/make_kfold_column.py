#!/usr/bin/env python3
"""Assign stratified k-fold IDs to the master dataset index and propagate them
to every derived index file, so fold membership is identical across all
modality-specific experiments (text, OCR, image, fusion).

Usage:
    python scripts/make_kfold_column.py \
        --source data/processed/dataset_index_v2.csv \
        --k 10 --seed 42 \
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

Design notes
------------
- Fold assignment is computed exactly once, on the master index that
  contains every tweet_id (dataset_index_v2.csv). Every other (filtered or
  OCR/image-augmented) index file receives its `fold` value through a
  tweet_id lookup instead of a fresh stratified split. This guarantees a
  given tweet sits in the same fold whether it is evaluated as text-only,
  OCR-only, image-only, or in any fusion setting -- so cross-modality deltas
  (e.g. "did adding the image help on this tweet?") stay paired at the
  tweet level instead of comparing different populations.
- The stratification key cascades language|domain|label -> language|label
  -> label, mirroring the fallback already used for the single
  train/val/test split in prepare_dataset.py, so a rare stratum never
  crashes StratifiedKFold. With this dataset every language|domain|label
  cell has >= 255 rows, so the richest key (language|domain|label) is
  expected to be selected.
- This script does NOT touch the existing `split` column (the single
  80/10/10 partition already used for the completed single-split runs).
  `fold` is an independent column that lives alongside it; nothing that
  already reads `split` is affected.
- Run this exactly once per (k, seed). Re-running with the same (k, seed)
  reproduces the same assignment (StratifiedKFold is deterministic given
  random_state), so it is safe to re-run --apply-to on new derived indexes
  later (e.g. after a fresh DeepSeek-OCR pass) as long as --source itself
  has not been touched in between.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedKFold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Master index CSV covering every tweet_id (e.g. dataset_index_v2.csv). "
        "Fold assignment is computed here and written back in place.",
    )
    parser.add_argument(
        "--apply-to",
        type=Path,
        nargs="*",
        default=[],
        help="Derived index CSVs that should inherit the fold assignment via a tweet_id lookup. "
        "Each file is overwritten in place with a `fold` column added/updated.",
    )
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--assignment-output",
        type=Path,
        default=None,
        help="Optional path to also write a standalone tweet_id,fold lookup CSV.",
    )
    return parser.parse_args()


def choose_stratify_key(df: pd.DataFrame, k: int) -> pd.Series:
    candidates: list[pd.Series] = []
    if {"language", "domain", "label"}.issubset(df.columns):
        candidates.append(
            df["language"].astype(str) + "|" + df["domain"].astype(str) + "|" + df["label"].astype(str)
        )
    if {"language", "label"}.issubset(df.columns):
        candidates.append(df["language"].astype(str) + "|" + df["label"].astype(str))
    candidates.append(df["label"].astype(str))

    for key in candidates:
        if key.value_counts().min() >= k:
            return key
    # Last resort: return the coarsest key even if it violates k-fold's
    # min-count requirement. StratifiedKFold will raise a clear error rather
    # than silently degrade, which is preferable to guessing.
    return candidates[-1]


def compute_folds(df: pd.DataFrame, k: int, seed: int) -> pd.Series:
    key = choose_stratify_key(df, k)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    fold = pd.Series(index=df.index, dtype="int64")
    for fold_id, (_, test_idx) in enumerate(skf.split(df, key)):
        fold.iloc[test_idx] = fold_id
    return fold


def main() -> None:
    args = parse_args()

    source_df = pd.read_csv(args.source)
    if "tweet_id" not in source_df.columns or "label" not in source_df.columns:
        raise ValueError(f"{args.source} must contain tweet_id and label columns.")
    if source_df["tweet_id"].duplicated().any():
        n_dupes = int(source_df["tweet_id"].duplicated().sum())
        raise ValueError(
            f"{args.source} has {n_dupes} duplicate tweet_id values; "
            "fold assignment requires unique tweet ids."
        )

    source_df["fold"] = compute_folds(source_df, args.k, args.seed)
    source_df.to_csv(args.source, index=False)
    print(f"Wrote fold column ({args.k} folds, seed={args.seed}) to {args.source}")

    if "language" in source_df.columns:
        print("Rows per language per fold:")
        print(source_df.groupby(["language", "fold"]).size().unstack(fill_value=0))
        label_col = "label_name" if "label_name" in source_df.columns else "label"
        hate_mask = (
            source_df[label_col].astype(str).str.lower().eq("hate")
            if label_col == "label_name"
            else source_df[label_col] == 2
        )
        print("Hate examples per language per fold:")
        print(source_df[hate_mask].groupby(["language", "fold"]).size().unstack(fill_value=0))

    lookup = source_df[["tweet_id", "fold"]].copy()
    if args.assignment_output:
        args.assignment_output.parent.mkdir(parents=True, exist_ok=True)
        lookup.to_csv(args.assignment_output, index=False)
        print(f"Wrote standalone fold lookup to {args.assignment_output}")

    for target_path in args.apply_to:
        if not target_path.exists():
            print(f"[skip] {target_path} does not exist yet")
            continue
        target_df = pd.read_csv(target_path)
        if "tweet_id" not in target_df.columns:
            raise ValueError(f"{target_path} does not contain a tweet_id column.")

        merged = target_df.drop(columns=["fold"], errors="ignore").merge(lookup, on="tweet_id", how="left")
        n_missing = int(merged["fold"].isna().sum())
        if n_missing:
            raise ValueError(
                f"{target_path}: {n_missing} rows have tweet_id values missing from {args.source}. "
                "Regenerate the master index / fold assignment before propagating, or check that "
                "this file was really derived from the same source."
            )
        merged["fold"] = merged["fold"].astype(int)
        merged.to_csv(target_path, index=False)
        print(f"Propagated fold column to {target_path} ({len(merged)} rows)")


if __name__ == "__main__":
    main()
