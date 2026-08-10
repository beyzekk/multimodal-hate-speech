#!/usr/bin/env python3
"""Run cached OCR for image paths in a prepared dataset index."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

from tqdm import tqdm


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend",
        choices=["easyocr", "paddleocr"],
        default="easyocr",
        help="OCR backend to use.",
    )
    parser.add_argument(
        "--index",
        type=Path,
        default=Path("data/processed/dataset_index_v2.csv"),
        help="Prepared dataset index CSV.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("."),
        help="Repository root used to resolve relative image paths.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/cache/ocr"),
        help="Directory for per-image OCR JSON cache files. Backend subdirectories are used.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("data/cache/ocr_models"),
        help="Directory where OCR backend model files are stored.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output index CSV with ocr_text populated. Defaults to *_ocr.csv.",
    )
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["tr", "en"],
        help="OCR language codes. EasyOCR accepts multiple; PaddleOCR uses the first.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
        help="Device for OCR. auto uses CUDA when the selected backend can see a GPU.",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Deprecated shortcut for --device cuda.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional number of rows to process for quick tests.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Re-run OCR and overwrite existing per-image cache files.",
    )
    return parser.parse_args()


def resolve_easyocr_gpu(device: str, legacy_gpu: bool) -> bool:
    requested_device = "cuda" if legacy_gpu else device
    if requested_device == "cpu":
        print("EasyOCR device: CPU")
        return False

    try:
        import torch  # noqa: PLC0415
    except ImportError:
        if requested_device == "cuda":
            raise SystemExit("PyTorch is required for --device cuda but is not installed.")
        print("EasyOCR device: CPU (PyTorch unavailable, auto fallback)")
        return False

    cuda_available = torch.cuda.is_available()
    if requested_device == "cuda" and not cuda_available:
        raise SystemExit(
            "CUDA was requested, but PyTorch cannot see a CUDA device in this session. "
            "Check nvidia-smi, drivers, container GPU passthrough, or run with --device cpu."
        )

    use_gpu = cuda_available
    if use_gpu:
        print(f"EasyOCR device: CUDA ({torch.cuda.get_device_name(0)})")
    else:
        print("EasyOCR device: CPU (auto fallback)")
    return use_gpu


def resolve_paddle_device(device: str, legacy_gpu: bool) -> str:
    requested_device = "cuda" if legacy_gpu else device
    if requested_device == "cpu":
        print("PaddleOCR device: CPU")
        return "cpu"

    try:
        import paddle  # noqa: PLC0415
    except ImportError as exc:
        raise SystemExit(
            "PaddleOCR backend requires paddlepaddle. Run: pip install paddleocr paddlepaddle"
        ) from exc

    cuda_available = bool(paddle.device.is_compiled_with_cuda())
    if requested_device == "cuda" and not cuda_available:
        raise SystemExit(
            "CUDA was requested for PaddleOCR, but the installed paddlepaddle build is CPU-only. "
            "Install a CUDA-enabled paddlepaddle build or run with --device cpu."
        )

    if cuda_available:
        print("PaddleOCR device: GPU")
        return "gpu"
    print("PaddleOCR device: CPU (auto fallback)")
    return "cpu"


def load_rows(index_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with index_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def cache_path(cache_dir: Path, image_path: str) -> Path:
    safe_name = image_path.replace("/", "__")
    return cache_dir / f"{safe_name}.json"


def read_cache(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_cache(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def run_easyocr(reader: object, image_path: Path) -> dict[str, object]:
    result = reader.readtext(str(image_path), detail=1, paragraph=False)
    items = [
        {
            "bbox": [[float(value) for value in point] for point in bbox],
            "text": text,
            "confidence": float(confidence),
        }
        for bbox, text, confidence in result
    ]
    return {
        "backend": "easyocr",
        "image_path": str(image_path),
        "text": " ".join(item["text"] for item in items).strip(),
        "items": items,
    }


def run_paddleocr(reader: object, image_path: Path) -> dict[str, object]:
    result = reader.predict(str(image_path))
    items = extract_paddle_items(result)
    return {
        "backend": "paddleocr",
        "image_path": str(image_path),
        "text": " ".join(item["text"] for item in items).strip(),
        "items": items,
    }


def extract_paddle_items(result: object) -> list[dict[str, object]]:
    pages = result if isinstance(result, list) else [result]
    items: list[dict[str, object]] = []
    for page in pages:
        page_data = normalize_paddle_result(page)

        rec_texts = page_data.get("rec_texts") or page_data.get("text") or []
        rec_scores = page_data.get("rec_scores") or page_data.get("scores") or []
        rec_polys = page_data.get("rec_polys") or page_data.get("dt_polys") or []
        if isinstance(rec_texts, str):
            rec_texts = [rec_texts]
        for idx, text in enumerate(rec_texts):
            if not text:
                continue
            score = rec_scores[idx] if idx < len(rec_scores) else None
            bbox = rec_polys[idx] if idx < len(rec_polys) else None
            items.append(
                {
                    "bbox": to_jsonable(bbox) if bbox is not None else None,
                    "text": str(text),
                    "confidence": float(score) if score is not None else None,
                }
            )

        # Legacy PaddleOCR format: [[bbox, (text, score)], ...]
        if not items and isinstance(page, list):
            for entry in page:
                if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                    continue
                bbox = entry[0]
                text_score = entry[1]
                if not isinstance(text_score, (list, tuple)) or len(text_score) < 1:
                    continue
                text = text_score[0]
                score = text_score[1] if len(text_score) > 1 else None
                items.append(
                    {
                        "bbox": to_jsonable(bbox),
                        "text": str(text),
                        "confidence": float(score) if score is not None else None,
                    }
                )
    return items


def normalize_paddle_result(page: object) -> dict[str, object]:
    if isinstance(page, dict):
        return page
    if hasattr(page, "json"):
        payload = page.json
        if callable(payload):
            payload = payload()
        if isinstance(payload, dict):
            return payload.get("res", payload)
    if hasattr(page, "res") and isinstance(page.res, dict):
        return page.res
    return {}


def to_jsonable(value: object) -> object:
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    try:
        json.dumps(value)
        return value
    except TypeError:
        return str(value)


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    backend_cache_dir = args.cache_dir / args.backend
    backend_model_dir = args.model_dir / args.backend
    backend_cache_dir.mkdir(parents=True, exist_ok=True)
    backend_model_dir.mkdir(parents=True, exist_ok=True)
    if args.output:
        output_path = args.output
    elif args.limit:
        output_path = args.index.with_name(
            f"{args.index.stem}_{args.backend}_ocr_limit{args.limit}.csv"
        )
    else:
        output_path = args.index.with_name(f"{args.index.stem}_{args.backend}_ocr.csv")

    rows, fieldnames = load_rows(args.index)
    if "ocr_text" not in fieldnames:
        fieldnames.append("ocr_text")
    if args.limit:
        rows = rows[: args.limit]

    if args.backend == "easyocr":
        try:
            import easyocr  # noqa: PLC0415
        except ImportError as exc:
            raise SystemExit(
                "EasyOCR is not installed. Activate the env and run: "
                "pip install -r requirements.txt"
            ) from exc
        use_gpu = resolve_easyocr_gpu(args.device, args.gpu)
        reader = easyocr.Reader(
            args.languages,
            gpu=use_gpu,
            model_storage_directory=str(backend_model_dir),
            user_network_directory=str(backend_model_dir / "user_network"),
        )
        run_ocr = run_easyocr
    else:
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(backend_model_dir.resolve()))
        os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "False")
        try:
            from paddleocr import PaddleOCR  # noqa: PLC0415
        except ImportError as exc:
            raise SystemExit(
                "PaddleOCR is not installed. Activate the env and run: "
                "pip install paddleocr paddlepaddle"
            ) from exc
        paddle_device = resolve_paddle_device(args.device, args.gpu)
        paddle_lang = args.languages[0] if args.languages else "tr"
        reader = PaddleOCR(
            lang=paddle_lang,
            device=paddle_device,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )
        run_ocr = run_paddleocr

    data_root = args.data_root.resolve()
    for row in tqdm(rows, desc="OCR"):
        image_paths = json.loads(row.get("image_paths") or "[]")
        texts: list[str] = []
        for image_path in image_paths:
            cache_file = cache_path(backend_cache_dir, image_path)
            cached = None if args.refresh_cache else read_cache(cache_file)
            if cached is None:
                absolute_image_path = data_root / image_path
                try:
                    cached = run_ocr(reader, absolute_image_path)
                except Exception as exc:  # noqa: BLE001 - cached so failed files are not retried forever.
                    cached = {
                        "backend": args.backend,
                        "image_path": str(absolute_image_path),
                        "text": "",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                write_cache(cache_file, cached)
            text = str(cached.get("text", "")).strip()
            if text:
                texts.append(text)
        row["ocr_text"] = " ".join(texts).strip()

    write_rows(output_path, rows, fieldnames)
    print(f"Wrote OCR-enriched index: {output_path}")


if __name__ == "__main__":
    main()
