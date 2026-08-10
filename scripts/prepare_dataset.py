#!/usr/bin/env python3
"""Build a normalized multimodal dataset index for Toraman22 hate speech data."""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm


LABEL_MAP = {"0": "Normal", "1": "Offensive", "2": "Hate"}
LANGUAGE_MAP = {"0": "Turkish", "1": "English"}
TOPIC_MAP = {
    "0": "Religion",
    "1": "Gender",
    "2": "Race",
    "3": "Politics",
    "4": "Sports",
}
EXPECTED_FIELDS = [
    "tweet_id",
    "user_id",
    "user_name",
    "screen_name",
    "verified",
    "created_at",
    "friends_count",
    "followers_count",
    "statuses_count",
    "favourites_count",
    "default_pic",
    "label",
    "topic",
    "language",
    "date",
    "text",
    "label_0",
    "label_1",
    "label_2",
    "label_score",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["v1", "v2"],
        default="v2",
        help="Dataset version to index.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("."),
        help="Repository root containing dataset_v*/ and images/.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for index, stats, and logs.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--test-size", type=float, default=0.1)
    parser.add_argument(
        "--subset-size",
        type=int,
        default=None,
        help="Optional quick-test subset size after parsing.",
    )
    parser.add_argument(
        "--verify-images",
        action="store_true",
        help="Open every matched image with Pillow and log invalid files.",
    )
    return parser.parse_args()


def dataset_path(data_root: Path, dataset: str) -> Path:
    return data_root / f"dataset_{dataset}" / f"Toraman22_hate_speech_{dataset}.tsv"


def read_rows(path: Path) -> tuple[list[dict[str, str]], list[dict[str, object]]]:
    rows: list[dict[str, str]] = []
    malformed: list[dict[str, object]] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != EXPECTED_FIELDS:
            raise ValueError(f"Unexpected TSV fields in {path}: {reader.fieldnames}")
        for line_number, row in enumerate(reader, start=2):
            missing = [field for field in EXPECTED_FIELDS if row.get(field) is None]
            if None in row or missing:
                malformed.append(
                    {
                        "line_number": line_number,
                        "tweet_id": row.get("tweet_id"),
                        "missing_fields": missing,
                        "extra_fields": row.get(None, []),
                    }
                )
                continue
            rows.append({field: row[field] for field in EXPECTED_FIELDS})
    return rows, malformed


def collect_images(image_dir: Path) -> dict[str, list[Path]]:
    images_by_tweet: dict[str, list[Path]] = defaultdict(list)
    for path in image_dir.iterdir():
        if not path.is_file():
            continue
        stem_parts = path.stem.rsplit("_", 1)
        if len(stem_parts) != 2:
            continue
        tweet_id, image_index = stem_parts
        if tweet_id.isdigit() and image_index.isdigit():
            images_by_tweet[tweet_id].append(path)
    for paths in images_by_tweet.values():
        paths.sort(key=lambda item: int(item.stem.rsplit("_", 1)[1]))
    return images_by_tweet


def verify_image(path: Path) -> str | None:
    try:
        with Image.open(path) as image:
            image.verify()
        return None
    except Exception as exc:  # noqa: BLE001 - logged for dataset QA.
        return f"{type(exc).__name__}: {exc}"


def split_rows(
    rows: list[dict[str, object]],
    val_size: float,
    test_size: float,
    seed: int,
) -> list[dict[str, object]]:
    if val_size < 0 or test_size < 0 or val_size + test_size >= 1:
        raise ValueError("--val-size and --test-size must be non-negative and sum to < 1.")

    stratify = choose_stratification(rows, val_size + test_size)
    train_rows, temp_rows = train_test_split(
        rows,
        test_size=val_size + test_size,
        random_state=seed,
        stratify=stratify,
    )
    relative_test_size = test_size / (val_size + test_size)
    temp_stratify = choose_stratification(temp_rows, relative_test_size)
    val_rows, test_rows = train_test_split(
        temp_rows,
        test_size=relative_test_size,
        random_state=seed,
        stratify=temp_stratify,
    )
    for row in train_rows:
        row["split"] = "train"
    for row in val_rows:
        row["split"] = "val"
    for row in test_rows:
        row["split"] = "test"
    return train_rows + val_rows + test_rows


def choose_stratification(
    rows: list[dict[str, object]],
    test_size: float,
) -> list[str] | None:
    candidates = [
        lambda row: f"{row['language']}|{row['domain']}|{row['label']}",
        lambda row: f"{row['language']}|{row['label']}",
        lambda row: str(row["label"]),
    ]
    n_rows = len(rows)
    n_test = max(1, round(n_rows * test_size))
    n_train = n_rows - n_test
    for make_key in candidates:
        keys = [make_key(row) for row in rows]
        counts = Counter(keys)
        n_classes = len(counts)
        if min(counts.values()) >= 2 and n_test >= n_classes and n_train >= n_classes:
            return keys
    return None


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_index(path: Path, rows: Iterable[dict[str, object]]) -> None:
    fields = [
        "tweet_id",
        "text",
        "label",
        "label_name",
        "language",
        "domain",
        "image_paths",
        "has_image",
        "ocr_text",
        "split",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            output = dict(row)
            output["image_paths"] = json.dumps(output["image_paths"], ensure_ascii=False)
            writer.writerow({field: output[field] for field in fields})


def summarize(rows: list[dict[str, object]]) -> dict[str, object]:
    image_count_dist = Counter(len(row["image_paths"]) for row in rows)
    return {
        "total_examples": len(rows),
        "label_distribution": dict(Counter(row["label_name"] for row in rows)),
        "language_distribution": dict(Counter(row["language"] for row in rows)),
        "domain_distribution": dict(Counter(row["domain"] for row in rows)),
        "split_distribution": dict(Counter(row["split"] for row in rows)),
        "has_image": {
            "true": sum(1 for row in rows if row["has_image"]),
            "false": sum(1 for row in rows if not row["has_image"]),
        },
        "image_count_per_tweet": dict(sorted(image_count_dist.items())),
        "ocr_text": {
            "empty": sum(1 for row in rows if not row["ocr_text"]),
            "filled": sum(1 for row in rows if row["ocr_text"]),
        },
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    data_root = args.data_root.resolve()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    source_path = dataset_path(data_root, args.dataset)
    image_dir = data_root / "images"
    rows, malformed_rows = read_rows(source_path)
    if args.subset_size:
        rows = rows[: args.subset_size]

    images_by_tweet = collect_images(image_dir)
    invalid_images: list[dict[str, str]] = []
    if args.verify_images:
        all_images = sorted({path for paths in images_by_tweet.values() for path in paths})
        for path in tqdm(all_images, desc="Verifying images"):
            error = verify_image(path)
            mime_type, _ = mimetypes.guess_type(path)
            if error or not (mime_type or "").startswith("image/"):
                invalid_images.append(
                    {
                        "image_path": str(path.relative_to(data_root)),
                        "error": error or f"Unexpected MIME type: {mime_type}",
                    }
                )

    invalid_image_set = {item["image_path"] for item in invalid_images}
    index_rows: list[dict[str, object]] = []
    for row in rows:
        image_paths = [
            str(path.relative_to(data_root))
            for path in images_by_tweet.get(row["tweet_id"], [])
            if str(path.relative_to(data_root)) not in invalid_image_set
        ]
        index_rows.append(
            {
                "tweet_id": row["tweet_id"],
                "text": row["text"],
                "label": int(row["label"]),
                "label_name": LABEL_MAP[row["label"]],
                "language": LANGUAGE_MAP[row["language"]],
                "domain": TOPIC_MAP[row["topic"]],
                "image_paths": image_paths,
                "has_image": bool(image_paths),
                "ocr_text": "",
            }
        )

    indexed = split_rows(index_rows, args.val_size, args.test_size, args.seed)
    suffix = f"{args.dataset}"
    if args.subset_size:
        suffix += f"_subset{args.subset_size}"
    index_path = output_dir / f"dataset_index_{suffix}.csv"
    stats_path = output_dir / f"dataset_stats_{suffix}.json"
    label_map_path = output_dir / "label_mapping.json"
    malformed_path = output_dir / f"malformed_rows_{suffix}.json"
    invalid_images_path = output_dir / f"invalid_images_{suffix}.json"

    write_index(index_path, indexed)
    write_json(stats_path, summarize(indexed))
    write_json(label_map_path, LABEL_MAP)
    write_json(malformed_path, malformed_rows)
    write_json(invalid_images_path, invalid_images)

    print(f"Wrote index: {index_path}")
    print(f"Wrote stats: {stats_path}")
    print(f"Malformed rows skipped: {len(malformed_rows)}")
    print(f"Invalid images excluded: {len(invalid_images)}")


if __name__ == "__main__":
    main()
