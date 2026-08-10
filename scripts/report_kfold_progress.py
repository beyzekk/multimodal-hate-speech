#!/usr/bin/env python3
"""Report per-experiment fold completion status under results/kfold/.

Useful after an interruption (crash, power loss, manual Ctrl+C): shows
exactly which folds already have a test_metrics.json (done, will be skipped
by run_kfold_experiment.sh) and which are still missing (will be trained on
the next run). You do not need to figure this out by hand -- re-running the
same run_kfold_text_stage.sh / run_kfold_multimodal_stage.sh command is
always safe, this script is purely for visibility into what that re-run will
actually do.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("results/kfold"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument(
        "--only-incomplete",
        action="store_true",
        help="Only list experiments that are not fully done.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.root.exists():
        raise SystemExit(f"{args.root} does not exist yet -- nothing has been run.")

    experiments = sorted(p for p in args.root.iterdir() if p.is_dir())
    if not experiments:
        raise SystemExit(f"No experiment directories under {args.root}.")

    done_count = 0
    incomplete: list[tuple[str, list[int], bool]] = []

    print(f"{'Experiment':45s} {'Folds done':>10s}  Missing folds")
    print("-" * 90)
    for exp_dir in experiments:
        completed = []
        missing = []
        for fold in range(args.k):
            metrics_path = exp_dir / f"fold{fold}" / "test_metrics.json"
            (completed if metrics_path.exists() else missing).append(fold)
        is_fully_done = len(missing) == 0
        has_summary = (exp_dir / "kfold_summary.json").exists()

        if is_fully_done:
            done_count += 1
            if not args.only_incomplete:
                summary_flag = "" if has_summary else "  (summary not yet aggregated -- run once more to write it)"
                print(f"{exp_dir.name:45s} {len(completed):>10d}/{args.k}  -{summary_flag}")
        else:
            incomplete.append((exp_dir.name, missing, has_summary))
            print(f"{exp_dir.name:45s} {len(completed):>10d}/{args.k}  {missing}")

    print("-" * 90)
    print(f"Fully done: {done_count}/{len(experiments)} experiments")
    if incomplete:
        print(f"Incomplete: {len(incomplete)} experiments -- re-run the stage script that produced them, it will skip finished folds and only train the missing ones listed above.")
    else:
        print("Everything under this root is complete.")


if __name__ == "__main__":
    main()
