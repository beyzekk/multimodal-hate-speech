#!/usr/bin/env python3
"""Train/evaluate a transformer classifier for text, OCR, or text+OCR inputs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hs_benchmark.data import LABEL_NAMES, Example, build_input_text, filter_split, read_index
from hs_benchmark.metrics import compute_metrics, write_metrics


class TextClassificationDataset(Dataset):
    def __init__(
        self,
        examples: list[Example],
        tokenizer: object,
        input_mode: str,
        max_length: int,
    ) -> None:
        self.examples = examples
        self.tokenizer = tokenizer
        self.input_mode = input_mode
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        example = self.examples[idx]
        text = build_input_text(
            example,
            self.input_mode,
            sep_token=getattr(self.tokenizer, "sep_token", None) or "[SEP]",
        )
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(example.label, dtype=torch.long)
        item["tweet_id"] = example.tweet_id
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("data/processed/dataset_index_v2.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/text_classifier"))
    parser.add_argument("--model-name", default="xlm-roberta-base")
    parser.add_argument("--input-mode", choices=["text", "ocr", "text_ocr"], default="text")
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-val-examples", type=int, default=None)
    parser.add_argument("--max-test-examples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Use bfloat16 autocast instead of float16. Needed for models like "
        "DeBERTa-v3 that raise 'Attempting to unscale FP16 gradients' under "
        "float16 GradScaler -- bf16 has the same exponent range as fp32 so it "
        "needs no loss scaling at all. Requires a GPU with bf16 support "
        "(Ampere/Blackwell and newer); falls back to fp32 with a warning "
        "otherwise. Mutually exclusive with --fp16.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=0,
        help="DataLoader worker processes for tokenization/collation. >0 overlaps "
        "CPU tokenization with GPU compute instead of doing it serially in the "
        "main process -- useful when nvidia-smi shows high GPU utilization but "
        "low memory use, which usually means the GPU is waiting on data loading.",
    )
    parser.add_argument(
        "--no-early-stopping",
        action="store_true",
        help="Skip validation-based checkpoint selection: train for a fixed number "
        "of epochs and evaluate the final epoch's model on the test set, without "
        "requiring a 'val' split. Matches the protocol in Toraman et al. 2022 "
        "(LREC), whose 10-fold cross-validation trains a fixed number of epochs "
        "per fold with no separate validation set (90%% train / 10%% test per "
        "fold). Use together with materialize_kfold_split.py --no-val.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA requested but torch.cuda.is_available() is false.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_max_length(requested_max_length: int, model: torch.nn.Module) -> tuple[int, int | None]:
    model_max_positions = getattr(model.config, "max_position_embeddings", None)
    if model_max_positions is None:
        return requested_max_length, None

    model_type = getattr(model.config, "model_type", "")
    if model_type in {"roberta", "xlm-roberta"}:
        padding_idx = getattr(model.config, "pad_token_id", 1)
        usable_max_length = int(model_max_positions) - int(padding_idx) - 1
    else:
        usable_max_length = int(model_max_positions)

    effective_max_length = min(requested_max_length, usable_max_length)
    return effective_max_length, usable_max_length


def collate_batch(batch: list[dict[str, object]]) -> dict[str, object]:
    tweet_ids = [str(item.pop("tweet_id")) for item in batch]
    collated = {
        key: torch.stack([item[key] for item in batch])
        for key in batch[0]
    }
    collated["tweet_ids"] = tweet_ids
    return collated


def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    predictions: list[dict[str, object]] = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            tweet_ids = batch.pop("tweet_ids")
            labels = batch["labels"].to(device, non_blocking=True)
            inputs = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
                if key != "labels"
            }
            logits = model(**inputs).logits
            preds = logits.argmax(dim=-1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            for tweet_id, label, pred in zip(tweet_ids, labels.cpu().tolist(), preds.cpu().tolist()):
                predictions.append(
                    {
                        "tweet_id": tweet_id,
                        "label": label,
                        "label_name": LABEL_NAMES[label],
                        "prediction": pred,
                        "prediction_name": LABEL_NAMES[pred],
                    }
                )
    return compute_metrics(y_true, y_pred), predictions


def write_predictions(path: Path, predictions: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["tweet_id", "label", "label_name", "prediction", "prediction_name"],
        )
        writer.writeheader()
        writer.writerows(predictions)


def main() -> None:
    args = parse_args()
    if args.fp16 and args.bf16:
        raise SystemExit("--fp16 and --bf16 are mutually exclusive; pick one.")
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    if args.bf16 and not (device.type == "cuda" and torch.cuda.is_bf16_supported()):
        print("--bf16 requested but not supported on this device; falling back to fp32.")
        args.bf16 = False
    args.output_dir.mkdir(parents=True, exist_ok=True)

    examples = read_index(args.index)
    train_examples = filter_split(examples, "train", args.max_train_examples)
    val_examples = filter_split(examples, "val", args.max_val_examples)
    test_examples = filter_split(examples, "test", args.max_test_examples)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_NAMES),
        id2label={idx: name for idx, name in enumerate(LABEL_NAMES)},
        label2id={name: idx for idx, name in enumerate(LABEL_NAMES)},
        ignore_mismatched_sizes=True,
    ).to(device)
    tokenizer_length = len(tokenizer)
    embedding_length = model.get_input_embeddings().weight.shape[0]
    resized_token_embeddings = tokenizer_length != embedding_length
    if resized_token_embeddings:
        model.resize_token_embeddings(tokenizer_length)
        print(
            "Resized token embeddings: "
            f"model={embedding_length} tokenizer={tokenizer_length}"
        )
    effective_max_length, model_usable_max_length = resolve_max_length(args.max_length, model)
    if effective_max_length != args.max_length:
        print(
            "Adjusted max_length for model position embeddings: "
            f"requested={args.max_length} effective={effective_max_length}"
        )

    train_dataset = TextClassificationDataset(train_examples, tokenizer, args.input_mode, effective_max_length)
    val_dataset = TextClassificationDataset(val_examples, tokenizer, args.input_mode, effective_max_length)
    test_dataset = TextClassificationDataset(test_examples, tokenizer, args.input_mode, effective_max_length)
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        **loader_kwargs,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        **loader_kwargs,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    update_steps_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    total_steps = update_steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=args.fp16 and device.type == "cuda")

    config = vars(args).copy()
    config["index"] = str(config["index"])
    config["output_dir"] = str(config["output_dir"])
    config["device_resolved"] = str(device)
    config["tokenizer_length"] = tokenizer_length
    config["embedding_length_before_resize"] = embedding_length
    config["resized_token_embeddings"] = resized_token_embeddings
    config["effective_max_length"] = effective_max_length
    config["model_usable_max_length"] = model_usable_max_length
    (args.output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    best_macro_f1 = -1.0
    best_dir = args.output_dir / "best_model"
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(progress, start=1):
            batch.pop("tweet_ids")
            labels = batch["labels"].to(device, non_blocking=True)
            inputs = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
                if key != "labels"
            }
            with torch.amp.autocast(
                "cuda",
                enabled=(args.fp16 or args.bf16) and device.type == "cuda",
                dtype=torch.bfloat16 if args.bf16 else torch.float16,
            ):
                loss = model(**inputs, labels=labels).loss
                loss = loss / args.gradient_accumulation_steps
            scaler.scale(loss).backward()
            running_loss += loss.item() * args.gradient_accumulation_steps
            if step % args.gradient_accumulation_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            progress.set_postfix(loss=f"{running_loss / step:.4f}")

        if args.no_early_stopping:
            print(f"Epoch {epoch}/{args.epochs} complete (--no-early-stopping: skipping validation).")
            continue

        val_metrics, _ = evaluate(model, val_loader, device)
        write_metrics(args.output_dir / f"val_metrics_epoch{epoch}.json", val_metrics)
        print(
            f"Epoch {epoch}: val macro_f1={val_metrics['macro_f1']:.4f} "
            f"weighted_f1={val_metrics['weighted_f1']:.4f}"
        )
        if float(val_metrics["macro_f1"]) > best_macro_f1:
            best_macro_f1 = float(val_metrics["macro_f1"])
            best_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    if args.no_early_stopping:
        # No validation-based selection: the fixed-epoch model already in memory
        # is the one that gets evaluated, matching the paper's protocol of a
        # fixed number of epochs per fold with no held-out validation set.
        final_dir = args.output_dir / "final_model"
        final_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(final_dir)
        tokenizer.save_pretrained(final_dir)
        test_metrics, test_predictions = evaluate(model, test_loader, device)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
        test_metrics, test_predictions = evaluate(model, test_loader, device)
        print(f"Best validation macro F1: {best_macro_f1:.4f}")

    write_metrics(args.output_dir / "test_metrics.json", test_metrics)
    write_predictions(args.output_dir / "test_predictions.csv", test_predictions)
    print(f"Test macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Test weighted F1: {test_metrics['weighted_f1']:.4f}")
    print(f"Wrote outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
