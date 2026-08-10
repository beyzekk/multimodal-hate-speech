#!/usr/bin/env python3
"""Run DeepSeek-OCR over image paths in a prepared dataset index."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


REQUIRED_TRANSFORMERS_VERSION = "4.46.3"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("data/processed/dataset_index_v2.csv"))
    parser.add_argument("--data-root", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/ocr/deepseek_ocr"))
    parser.add_argument("--model-name", default="deepseek-ai/DeepSeek-OCR")
    parser.add_argument(
        "--model-revision",
        default="9f30c71f441d010e5429c532364a86705536c53a",
        help="Pinned Hugging Face revision for reproducible remote model code.",
    )
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument(
        "--attn-implementation",
        choices=["flash_attention_2", "eager"],
        default="flash_attention_2",
    )
    parser.add_argument("--prompt", default="<image>\nFree OCR.")
    parser.add_argument("--base-size", type=int, default=1024)
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Cap DeepSeek's hard-coded 8192-token generation limit.",
    )
    parser.add_argument("--crop-mode", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--refresh-cache", action="store_true")
    return parser.parse_args()


def load_rows(index_path: Path) -> tuple[list[dict[str, str]], list[str]]:
    with index_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        return list(reader), list(reader.fieldnames or [])


def write_rows(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def cache_path(cache_dir: Path, image_path: str) -> Path:
    safe_name = image_path.replace("/", "__")
    return cache_dir / f"{safe_name}.json"


def read_cache(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def write_cache(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def cache_matches_settings(
    payload: dict[str, object],
    prompt: str,
    base_size: int,
    image_size: int,
    crop_mode: bool,
    max_new_tokens: int,
) -> bool:
    expected = {
        "prompt": prompt,
        "base_size": base_size,
        "image_size": image_size,
        "crop_mode": crop_mode,
        "max_new_tokens": max_new_tokens,
    }
    return all(payload.get(key) == value for key, value in expected.items())


def resolve_dtype(dtype_name: str) -> torch.dtype:
    if dtype_name == "bfloat16":
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    return torch.float32


def cap_generation_length(model: object, max_new_tokens: int) -> None:
    original_generate = model.generate

    def generate_with_cap(*args: object, **kwargs: object) -> object:
        requested = int(kwargs.get("max_new_tokens", max_new_tokens))
        kwargs["max_new_tokens"] = min(requested, max_new_tokens)
        return original_generate(*args, **kwargs)

    model.generate = generate_with_cap


def validate_transformers_version() -> None:
    installed = importlib.metadata.version("transformers")
    if installed != REQUIRED_TRANSFORMERS_VERSION:
        raise SystemExit(
            "DeepSeek-OCR requires transformers=="
            f"{REQUIRED_TRANSFORMERS_VERSION}; this environment has {installed}. "
            "Activate .venv-deepseek-ocr and install "
            "requirements-deepseek-ocr.txt. Do not change the main .venv."
        )


def extract_text(result: object) -> str:
    if result is None:
        return ""
    if isinstance(result, str):
        return result.strip()
    if isinstance(result, dict):
        for key in ("text", "result", "output", "markdown"):
            if key in result:
                return extract_text(result[key])
    if isinstance(result, (list, tuple)):
        return " ".join(extract_text(item) for item in result).strip()
    return str(result).strip()


def safe_image_stem(image_path: str) -> str:
    return image_path.replace("/", "__").rsplit(".", 1)[0]


def read_saved_text(output_path: Path) -> str:
    if not output_path.exists():
        return ""
    candidates: list[Path] = []
    for pattern in ("*.mmd", "*.md", "*.txt", "*.json"):
        candidates.extend(sorted(output_path.rglob(pattern)))
    for candidate in candidates:
        try:
            if candidate.suffix == ".json":
                payload = json.loads(candidate.read_text(encoding="utf-8"))
                text = extract_text(payload)
            else:
                text = candidate.read_text(encoding="utf-8").strip()
        except Exception:
            continue
        if text:
            return text
    return ""


def run_deepseek_ocr(
    model: object,
    tokenizer: object,
    image_path: Path,
    output_path: Path,
    prompt: str,
    base_size: int,
    image_size: int,
    crop_mode: bool,
    max_new_tokens: int,
) -> dict[str, object]:
    result = model.infer(
        tokenizer,
        prompt=prompt,
        image_file=str(image_path),
        output_path=str(output_path),
        base_size=base_size,
        image_size=image_size,
        crop_mode=crop_mode,
        save_results=True,
        test_compress=True,
    )
    text = extract_text(result) or read_saved_text(output_path)
    return {
        "backend": "deepseek_ocr",
        "image_path": str(image_path),
        "text": text,
        "raw_result": extract_text(result),
        "prompt": prompt,
        "base_size": base_size,
        "image_size": image_size,
        "crop_mode": crop_mode,
        "max_new_tokens": max_new_tokens,
    }


def main() -> None:
    args = parse_args()
    validate_transformers_version()
    model_dtype = resolve_dtype(args.dtype)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    result_dir = args.cache_dir / "model_outputs"
    result_dir.mkdir(parents=True, exist_ok=True)

    if args.output:
        output_path = args.output
    elif args.limit:
        output_path = args.index.with_name(f"{args.index.stem}_deepseek_ocr_limit{args.limit}.csv")
    else:
        output_path = args.index.with_name(f"{args.index.stem}_deepseek_ocr.csv")

    rows, fieldnames = load_rows(args.index)
    if "ocr_text" not in fieldnames:
        fieldnames.append("ocr_text")
    if args.limit:
        rows = rows[: args.limit]

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but torch.cuda.is_available() is false.")

    tokenizer = None
    model = None

    data_root = args.data_root.resolve()
    for row in tqdm(rows, desc="DeepSeek-OCR"):
        image_paths = json.loads(row.get("image_paths") or "[]")
        texts: list[str] = []
        for image_path in image_paths:
            cached_file = cache_path(args.cache_dir, image_path)
            per_image_output = result_dir / safe_image_stem(image_path)
            cached = None if args.refresh_cache else read_cache(cached_file)
            if cached is not None and not cache_matches_settings(
                cached,
                args.prompt,
                args.base_size,
                args.image_size,
                args.crop_mode,
                args.max_new_tokens,
            ):
                cached = None
            if cached is not None and not str(cached.get("text", "")).strip():
                saved_text = read_saved_text(per_image_output)
                if saved_text:
                    cached["text"] = saved_text
                    write_cache(cached_file, cached)
            if cached is None:
                if model is None:
                    tokenizer = AutoTokenizer.from_pretrained(
                        args.model_name,
                        revision=args.model_revision,
                        trust_remote_code=True,
                    )
                    model = AutoModel.from_pretrained(
                        args.model_name,
                        revision=args.model_revision,
                        trust_remote_code=True,
                        use_safetensors=True,
                        torch_dtype=model_dtype,
                        low_cpu_mem_usage=True,
                        _attn_implementation=args.attn_implementation,
                    )
                    model = model.eval().to(device=args.device, dtype=model_dtype)
                    cap_generation_length(model, args.max_new_tokens)
                absolute_image_path = data_root / image_path
                per_image_output.mkdir(parents=True, exist_ok=True)
                try:
                    cached = run_deepseek_ocr(
                        model,
                        tokenizer,
                        absolute_image_path,
                        per_image_output,
                        args.prompt,
                        args.base_size,
                        args.image_size,
                        args.crop_mode,
                        args.max_new_tokens,
                    )
                except Exception as exc:  # noqa: BLE001 - cache failed OCR attempts.
                    cached = {
                        "backend": "deepseek_ocr",
                        "image_path": str(absolute_image_path),
                        "text": "",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                write_cache(cached_file, cached)
            text = str(cached.get("text", "")).strip()
            if text:
                texts.append(text)
        row["ocr_text"] = " ".join(texts).strip()

    write_rows(output_path, rows, fieldnames)
    print(f"Wrote DeepSeek-OCR enriched index: {output_path}")


if __name__ == "__main__":
    main()
