#!/usr/bin/env python3
"""Create Turkish-only and English-only dataset indexes from prepared CSV files."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd


LANGUAGE_SUFFIXES = {
    "Turkish": "tr",
    "English": "en",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "indexes",
        nargs="+",
        type=Path,
        help="Prepared dataset index CSV files to split by language.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory. Defaults to each input file directory.",
    )
    return parser.parse_args()


def summarize(df: pd.DataFrame) -> dict[str, object]:
    summary: dict[str, object] = {
        "total_examples": int(len(df)),
        "split_distribution": dict(Counter(df["split"])),
        "label_distribution": dict(Counter(df["label_name"])),
        "language_distribution": dict(Counter(df["language"])),
    }
    if "domain" in df.columns:
        summary["domain_distribution"] = dict(Counter(df["domain"]))
    if "has_image" in df.columns:
        has_image = df["has_image"].astype(str).str.lower().isin({"true", "1"})
        summary["has_image"] = {
            "true": int(has_image.sum()),
            "false": int((~has_image).sum()),
        }
    if "ocr_text" in df.columns:
        ocr_nonempty = df["ocr_text"].fillna("").astype(str).str.strip().ne("")
        summary["ocr_text"] = {
            "filled": int(ocr_nonempty.sum()),
            "empty": int((~ocr_nonempty).sum()),
        }
    return summary


def output_paths(index_path: Path, output_dir: Path | None, suffix: str) -> tuple[Path, Path]:
    directory = output_dir or index_path.parent
    stem = index_path.stem
    index_output = directory / f"{stem}_{suffix}.csv"
    stats_output = directory / f"{stem}_{suffix}_stats.json"
    return index_output, stats_output


def write_language_index(index_path: Path, language: str, suffix: str, output_dir: Path | None) -> None:
    df = pd.read_csv(index_path)
    if "language" not in df.columns:
        raise ValueError(f"{index_path} does not contain a language column.")

    selected = df[df["language"] == language].copy()
    index_output, stats_output = output_paths(index_path, output_dir, suffix)
    index_output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(index_output, index=False)
    stats_output.write_text(
        json.dumps(summarize(selected), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    split_counts = selected["split"].value_counts().to_dict()
    print(f"Wrote {index_output} ({len(selected)} rows, splits={split_counts})")
    print(f"Wrote {stats_output}")


def main() -> None:
    args = parse_args()
    for index_path in args.indexes:
        for language, suffix in LANGUAGE_SUFFIXES.items():
            write_language_index(index_path, language, suffix, args.output_dir)


if __name__ == "__main__":
    main()
