#!/usr/bin/env python3
"""Evaluate a majority-class baseline on a prepared dataset index."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hs_benchmark.data import LABEL_NAMES, filter_split, label_distribution, read_index
from hs_benchmark.metrics import compute_metrics, write_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("data/processed/dataset_index_v2.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/majority_baseline"))
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--eval-split", default="test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    examples = read_index(args.index)
    train_examples = filter_split(examples, args.train_split)
    eval_examples = filter_split(examples, args.eval_split)
    majority_label = Counter(example.label for example in train_examples).most_common(1)[0][0]
    y_true = [example.label for example in eval_examples]
    y_pred = [majority_label for _ in eval_examples]
    metrics = compute_metrics(y_true, y_pred)
    metrics["majority_label"] = {
        "id": majority_label,
        "name": LABEL_NAMES[majority_label],
    }
    metrics["train_distribution"] = label_distribution(train_examples)
    metrics["eval_distribution"] = label_distribution(eval_examples)
    output_path = args.output_dir / f"{args.eval_split}_metrics.json"
    write_metrics(output_path, metrics)
    print(f"Majority label: {LABEL_NAMES[majority_label]} ({majority_label})")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1: {metrics['macro_f1']:.4f}")
    print(f"Weighted F1: {metrics['weighted_f1']:.4f}")
    print(f"Wrote metrics: {output_path}")


if __name__ == "__main__":
    main()

