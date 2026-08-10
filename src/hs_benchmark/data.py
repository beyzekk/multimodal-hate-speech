from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path


LABEL_NAMES = ["Normal", "Offensive", "Hate"]


@dataclass(frozen=True)
class Example:
    tweet_id: str
    text: str
    ocr_text: str
    label: int
    label_name: str
    language: str
    domain: str
    image_paths: list[str]
    split: str


def read_index(path: Path) -> list[Example]:
    examples: list[Example] = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            examples.append(
                Example(
                    tweet_id=row["tweet_id"],
                    text=row.get("text", ""),
                    ocr_text=row.get("ocr_text", ""),
                    label=int(row["label"]),
                    label_name=row.get("label_name", LABEL_NAMES[int(row["label"])]),
                    language=row.get("language", ""),
                    domain=row.get("domain", ""),
                    image_paths=json.loads(row.get("image_paths") or "[]"),
                    split=row["split"],
                )
            )
    return examples


def filter_split(examples: list[Example], split: str, limit: int | None = None) -> list[Example]:
    selected = [example for example in examples if example.split == split]
    if limit is not None:
        selected = selected[:limit]
    return selected


def build_input_text(example: Example, input_mode: str, sep_token: str = "[SEP]") -> str:
    text = example.text.strip()
    ocr_text = example.ocr_text.strip()
    if input_mode == "text":
        return text
    if input_mode == "ocr":
        return ocr_text or "[NO_OCR]"
    if input_mode == "text_ocr":
        if ocr_text:
            return f"{text} {sep_token} {ocr_text}".strip()
        return text
    raise ValueError(f"Unsupported input mode: {input_mode}")


def label_distribution(examples: list[Example]) -> dict[str, int]:
    counts = {name: 0 for name in LABEL_NAMES}
    for example in examples:
        counts[LABEL_NAMES[example.label]] += 1
    return counts
