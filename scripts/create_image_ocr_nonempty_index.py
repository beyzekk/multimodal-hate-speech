#!/usr/bin/env python3
"""Create indexes containing examples with at least one readable image and nonempty OCR text."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("indexes", nargs="+", type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    return parser.parse_args()


def has_existing_image(paths_json: object, data_root: Path) -> bool:
    try:
        paths = json.loads(paths_json or "[]")
    except TypeError:
        paths = []
    return any((data_root / image_path).is_file() for image_path in paths)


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
        if "image_paths" not in df.columns:
            raise ValueError(f"{index_path} does not contain an image_paths column.")

        ocr_nonempty = df["ocr_text"].fillna("").astype(str).str.strip().ne("")
        image_exists = df["image_paths"].apply(lambda value: has_existing_image(value, args.data_root))
        selected = df[ocr_nonempty & image_exists].copy()

        output_path = index_path.with_name(f"{index_path.stem}_image_ocr_nonempty.csv")
        stats_path = index_path.with_name(f"{index_path.stem}_image_ocr_nonempty_stats.json")
        selected.to_csv(output_path, index=False)
        stats_path.write_text(
            json.dumps(summarize(selected), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {output_path} ({len(selected)} rows)")
        print(f"Wrote {stats_path}")


if __name__ == "__main__":
    main()
