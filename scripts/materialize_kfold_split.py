#!/usr/bin/env python3
"""Materialize a train/val/test `split` column for one fold of a k-fold run.

Given an index CSV that already has a `fold` column (see
scripts/make_kfold_column.py), this writes a copy where the `split` column
is rewritten so that:

    - rows with fold == test_fold            -> "test"
    - rows with fold == (test_fold + 1) % k   -> "val"   (unless --no-val)
    - every other row                        -> "train"

This reproduces the ~80/10/10 train/val/test ratio used everywhere else in
this project (and the shape expected by hs_benchmark.data.read_index /
filter_split, which every trainer script uses), while guaranteeing that
across the k runs for test_fold = 0..k-1, every row serves as "test" exactly
once -- i.e. proper k-fold cross-validation. The validation fold rotates
alongside the test fold so no row is ever reused as both val and test within
the same run, and it stays out of the training set like a normal held-out
validation split.

Pass --no-val to reproduce Toraman et al. 2022 (LREC)'s exact per-fold
ratio instead: 90% train / 10% test, no validation split. Use this together
with train_text_classifier.py --no-early-stopping, which trains a fixed
number of epochs and evaluates the final epoch's model, since there is no
validation set left to pick a "best" checkpoint from.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--test-fold", type=int, required=True)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--no-val",
        action="store_true",
        help="Do not carve out a validation fold; everything except the test fold "
        "becomes train (90%%/10%% per fold, matching Toraman et al. 2022 (LREC)).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.test_fold < args.k:
        raise ValueError(f"--test-fold must be in [0, {args.k}), got {args.test_fold}")

    df = pd.read_csv(args.index)
    if "fold" not in df.columns:
        raise ValueError(
            f"{args.index} has no `fold` column. Run scripts/make_kfold_column.py first "
            "(as --source if this is the master index, or --apply-to otherwise)."
        )

    val_fold = None if args.no_val else (args.test_fold + 1) % args.k
    split = pd.Series("train", index=df.index)
    split[df["fold"] == args.test_fold] = "test"
    if val_fold is not None:
        split[df["fold"] == val_fold] = "val"
    df["split"] = split

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    counts = df["split"].value_counts().to_dict()
    print(f"Wrote {args.output}: test_fold={args.test_fold} val_fold={val_fold} counts={counts}")


if __name__ == "__main__":
    main()
