#!/usr/bin/env python3
"""Aggregate per-fold test_metrics.json files into a mean +/- std summary.

Expects a directory laid out as:

    <output_dir>/fold0/test_metrics.json
    <output_dir>/fold1/test_metrics.json
    ...
    <output_dir>/fold{k-1}/test_metrics.json

(the layout produced by scripts/run_kfold_experiment.sh), and writes
<output_dir>/kfold_summary.json and <output_dir>/kfold_summary.md.

Weighted precision/recall/F1 are reported explicitly (not just accuracy)
to stay comparable with Toraman et al. 2022 (LREC), whose 10-fold protocol
reports weighted P/R/F1 and deliberately avoids accuracy because the
dataset is class-imbalanced.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

LABELS = ["Normal", "Offensive", "Hate"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory containing fold0/, fold1/, ... subdirectories, each with test_metrics.json.",
    )
    parser.add_argument("--k", type=int, default=10)
    return parser.parse_args()


def mean_std(values: list[float]) -> tuple[float, float]:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    return mean, std


def main() -> None:
    args = parse_args()

    fold_metrics = []
    missing = []
    for fold_id in range(args.k):
        metrics_path = args.output_dir / f"fold{fold_id}" / "test_metrics.json"
        if not metrics_path.exists():
            missing.append(fold_id)
            continue
        fold_metrics.append(json.loads(metrics_path.read_text(encoding="utf-8")))

    if missing:
        print(f"WARNING: missing folds {missing}; summary computed over {len(fold_metrics)}/{args.k} folds.")
    if not fold_metrics:
        raise SystemExit(f"No completed folds found under {args.output_dir}")

    summary: dict[str, object] = {"n_folds": len(fold_metrics), "missing_folds": missing}

    for key in ["accuracy", "macro_f1", "weighted_f1"]:
        values = [m[key] for m in fold_metrics]
        mean, std = mean_std(values)
        summary[key] = {"mean": mean, "std": std, "values": values}

    per_class_summary: dict[str, dict[str, object]] = {}
    for label in LABELS:
        entry = {}
        for metric_key in ["f1-score", "precision", "recall"]:
            values = [m["per_class"][label][metric_key] for m in fold_metrics]
            mean, std = mean_std(values)
            entry[metric_key.replace("-score", "")] = {"mean": mean, "std": std, "values": values}
        per_class_summary[label] = entry
    summary["per_class"] = per_class_summary

    weighted_precision = [m["per_class"]["weighted avg"]["precision"] for m in fold_metrics]
    weighted_recall = [m["per_class"]["weighted avg"]["recall"] for m in fold_metrics]
    wp_mean, wp_std = mean_std(weighted_precision)
    wr_mean, wr_std = mean_std(weighted_recall)
    summary["weighted_precision"] = {"mean": wp_mean, "std": wp_std}
    summary["weighted_recall"] = {"mean": wr_mean, "std": wr_std}

    summary_path = args.output_dir / "kfold_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        f"# K-fold summary: {args.output_dir.name}",
        "",
        f"Folds aggregated: {len(fold_metrics)}/{args.k}" + (f" (missing: {missing})" if missing else ""),
        "",
        "| Metric | Mean | Std |",
        "|---|---:|---:|",
        f"| Accuracy | {summary['accuracy']['mean']:.4f} | {summary['accuracy']['std']:.4f} |",
        f"| Macro F1 | {summary['macro_f1']['mean']:.4f} | {summary['macro_f1']['std']:.4f} |",
        f"| Weighted F1 | {summary['weighted_f1']['mean']:.4f} | {summary['weighted_f1']['std']:.4f} |",
        f"| Weighted Precision | {wp_mean:.4f} | {wp_std:.4f} |",
        f"| Weighted Recall | {wr_mean:.4f} | {wr_std:.4f} |",
        "",
        "| Class | Precision mean±std | Recall mean±std | F1 mean±std |",
        "|---|---:|---:|---:|",
    ]
    for label in LABELS:
        p, r, f1 = per_class_summary[label]["precision"], per_class_summary[label]["recall"], per_class_summary[label]["f1"]
        md_lines.append(
            f"| {label} | {p['mean']:.4f} ± {p['std']:.4f} | {r['mean']:.4f} ± {r['std']:.4f} | "
            f"{f1['mean']:.4f} ± {f1['std']:.4f} |"
        )
    md_path = args.output_dir / "kfold_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"Wrote {summary_path}")
    print(f"Wrote {md_path}")
    print(
        f"Weighted F1: {summary['weighted_f1']['mean']:.4f} +/- {summary['weighted_f1']['std']:.4f} "
        f"(n_folds={len(fold_metrics)})"
    )


if __name__ == "__main__":
    main()
