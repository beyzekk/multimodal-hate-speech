#!/usr/bin/env python3
"""Create OCR-nonempty indexes from OCR-enriched dataset CSV files."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("indexes", nargs="+", type=Path)
    return parser.parse_args()


def summarize(df: pd.DataFrame) -> dict[str, object]:
    return {
        "total_examples": int(len(df)),
        "split_distribution": dict(Counter(df["split"])),
        "label_distribution": dict(Counter(df["label_name"])),
        "language_distribution": dict(Counter(df["language"])),
        "ocr_text": {
            "filled": int(df["ocr_text"].fillna("").astype(str).str.strip().ne("").sum()),
            "empty": int(df["ocr_text"].fillna("").astype(str).str.strip().eq("").sum()),
        },
    }


def main() -> None:
    args = parse_args()
    for index_path in args.indexes:
        df = pd.read_csv(index_path)
        if "ocr_text" not in df.columns:
            raise ValueError(f"{index_path} does not contain an ocr_text column.")
        selected = df[df["ocr_text"].fillna("").astype(str).str.strip().ne("")].copy()
        output_path = index_path.with_name(f"{index_path.stem}_ocr_nonempty.csv")
        stats_path = index_path.with_name(f"{index_path.stem}_ocr_nonempty_stats.json")
        selected.to_csv(output_path, index=False)
        stats_path.write_text(
            json.dumps(summarize(selected), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {output_path} ({len(selected)} rows)")
        print(f"Wrote {stats_path}")


if __name__ == "__main__":
    main()
