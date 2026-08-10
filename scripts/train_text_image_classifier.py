#!/usr/bin/env python3
"""Train/evaluate a text + image fusion classifier."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import open_clip
import timm
import torch
import torchvision.models as tv_models
from PIL import Image
from timm.data import create_transform, resolve_data_config
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hs_benchmark.data import LABEL_NAMES, Example, build_input_text, filter_split, label_distribution, read_index
from hs_benchmark.metrics import compute_metrics, write_metrics


class ClipImageEncoder(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model.encode_image(images)


class TextImageDataset(Dataset):
    def __init__(
        self,
        examples: list[Example],
        data_root: Path,
        tokenizer: object,
        image_preprocess: object,
        input_mode: str,
        max_length: int,
        max_images_per_example: int,
    ) -> None:
        self.examples = examples
        self.data_root = data_root
        self.tokenizer = tokenizer
        self.image_preprocess = image_preprocess
        self.input_mode = input_mode
        self.max_length = max_length
        self.max_images_per_example = max_images_per_example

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
        images: list[torch.Tensor] = []
        for image_path in example.image_paths[: self.max_images_per_example]:
            path = self.data_root / image_path
            if not path.is_file():
                continue
            with Image.open(path) as image:
                images.append(self.image_preprocess(image.convert("RGB")))
        if not images:
            raise RuntimeError(f"No readable images for tweet_id={example.tweet_id}")

        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["images"] = torch.stack(images)
        item["labels"] = torch.tensor(example.label, dtype=torch.long)
        item["tweet_id"] = example.tweet_id
        return item


class FusionClassifier(torch.nn.Module):
    def __init__(
        self,
        text_dim: int,
        image_dim: int,
        hidden_dim: int,
        dropout: float,
        fusion: str,
    ) -> None:
        super().__init__()
        self.fusion = fusion
        self.text_projection = torch.nn.Sequential(
            torch.nn.Linear(text_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
        )
        self.image_projection = torch.nn.Sequential(
            torch.nn.Linear(image_dim, hidden_dim),
            torch.nn.LayerNorm(hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
        )
        if fusion == "concat":
            classifier_input_dim = hidden_dim * 2
        elif fusion == "gated":
            self.gate = torch.nn.Sequential(
                torch.nn.Linear(hidden_dim * 2, hidden_dim),
                torch.nn.GELU(),
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.Sigmoid(),
            )
            classifier_input_dim = hidden_dim
        else:
            raise ValueError(f"Unsupported fusion: {fusion}")

        self.classifier = torch.nn.Sequential(
            torch.nn.Dropout(dropout),
            torch.nn.Linear(classifier_input_dim, hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, len(LABEL_NAMES)),
        )

    def forward(self, text_features: torch.Tensor, image_features: torch.Tensor) -> torch.Tensor:
        text_hidden = self.text_projection(text_features)
        image_hidden = self.image_projection(image_features)
        if self.fusion == "concat":
            fused = torch.cat([text_hidden, image_hidden], dim=-1)
        else:
            gate = self.gate(torch.cat([text_hidden, image_hidden], dim=-1))
            fused = gate * text_hidden + (1.0 - gate) * image_hidden
        return self.classifier(fused)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("data/processed/dataset_index_v2_paddleocr_docker_image_nonempty_tr.csv"))
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("results/text_image_fusion"))
    parser.add_argument("--text-model-name", default="dbmdz/bert-base-turkish-cased")
    parser.add_argument("--input-mode", choices=["text", "text_ocr"], default="text")
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--image-encoder", choices=["open_clip", "torchvision", "timm"], default="open_clip")
    parser.add_argument("--image-model-name", default="ViT-B-32")
    parser.add_argument("--image-pretrained", default="laion2b_s34b_b79k")
    parser.add_argument("--fusion", choices=["concat", "gated"], default="gated")
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--head-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-images-per-example", type=int, default=4)
    parser.add_argument("--class-weight", choices=["none", "balanced"], default="none")
    parser.add_argument("--max-train-examples", type=int, default=None)
    parser.add_argument("--max-val-examples", type=int, default=None)
    parser.add_argument("--max-test-examples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--fp16", action="store_true")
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
    return min(requested_max_length, usable_max_length), usable_max_length


def load_open_clip_encoder(
    model_name: str,
    pretrained: str,
    device: torch.device,
) -> tuple[torch.nn.Module, object, int]:
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        device=device,
    )
    feature_dim = getattr(model.visual, "output_dim", None) or getattr(model, "embed_dim", None)
    if feature_dim is None:
        raise SystemExit("Could not infer OpenCLIP image feature dimension.")
    return ClipImageEncoder(model), preprocess, int(feature_dim)


def load_torchvision_encoder(
    model_name: str,
    pretrained: str,
    device: torch.device,
) -> tuple[torch.nn.Module, object, int]:
    use_weights = pretrained.lower() not in {"", "none", "false", "0"}
    if model_name == "resnet50":
        weights = tv_models.ResNet50_Weights.DEFAULT if use_weights else None
        model = tv_models.resnet50(weights=weights)
        feature_dim = model.fc.in_features
        model.fc = torch.nn.Identity()
        preprocess = weights.transforms() if weights else tv_models.ResNet50_Weights.DEFAULT.transforms()
    elif model_name == "efficientnet_b0":
        weights = tv_models.EfficientNet_B0_Weights.DEFAULT if use_weights else None
        model = tv_models.efficientnet_b0(weights=weights)
        feature_dim = model.classifier[1].in_features
        model.classifier = torch.nn.Identity()
        preprocess = weights.transforms() if weights else tv_models.EfficientNet_B0_Weights.DEFAULT.transforms()
    elif model_name == "vit_b_16":
        weights = tv_models.ViT_B_16_Weights.DEFAULT if use_weights else None
        model = tv_models.vit_b_16(weights=weights)
        feature_dim = model.heads.head.in_features
        model.heads = torch.nn.Identity()
        preprocess = weights.transforms() if weights else tv_models.ViT_B_16_Weights.DEFAULT.transforms()
    else:
        raise SystemExit("Unsupported torchvision model. Use one of: resnet50, efficientnet_b0, vit_b_16.")
    return model.to(device), preprocess, int(feature_dim)


def load_timm_encoder(
    model_name: str,
    pretrained: str,
    device: torch.device,
) -> tuple[torch.nn.Module, object, int]:
    use_pretrained = pretrained.lower() not in {"", "none", "false", "0"}
    model = timm.create_model(model_name, pretrained=use_pretrained, num_classes=0)
    config = resolve_data_config({}, model=model)
    preprocess = create_transform(**config)
    feature_dim = getattr(model, "num_features", None)
    if feature_dim is None:
        raise SystemExit("Could not infer timm image feature dimension.")
    return model.to(device), preprocess, int(feature_dim)


def load_image_encoder(args: argparse.Namespace, device: torch.device) -> tuple[torch.nn.Module, object, int]:
    if args.image_encoder == "open_clip":
        return load_open_clip_encoder(args.image_model_name, args.image_pretrained, device)
    if args.image_encoder == "torchvision":
        return load_torchvision_encoder(args.image_model_name, args.image_pretrained, device)
    if args.image_encoder == "timm":
        return load_timm_encoder(args.image_model_name, args.image_pretrained, device)
    raise ValueError(f"Unsupported encoder: {args.image_encoder}")


def has_existing_image(example: Example, data_root: Path) -> bool:
    return any((data_root / image_path).is_file() for image_path in example.image_paths)


def collate_batch(batch: list[dict[str, object]]) -> dict[str, object]:
    image_counts = [item["images"].shape[0] for item in batch]
    tweet_ids = [str(item.pop("tweet_id")) for item in batch]
    images = torch.cat([item.pop("images") for item in batch], dim=0)
    collated = {
        key: torch.stack([item[key] for item in batch])
        for key in batch[0]
    }
    collated["images"] = images
    collated["image_counts"] = image_counts
    collated["tweet_ids"] = tweet_ids
    return collated


def pool_image_features(features: torch.Tensor, image_counts: list[int]) -> torch.Tensor:
    pooled: list[torch.Tensor] = []
    start = 0
    for count in image_counts:
        end = start + count
        pooled.append(features[start:end].mean(dim=0))
        start = end
    return torch.stack(pooled)


def pool_text_features(outputs: object, attention_mask: torch.Tensor) -> torch.Tensor:
    pooler_output = getattr(outputs, "pooler_output", None)
    if pooler_output is not None:
        return pooler_output
    last_hidden_state = outputs.last_hidden_state
    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp_min(1e-12)
    return summed / counts


def encode_images(
    image_encoder: torch.nn.Module,
    images: torch.Tensor,
    image_counts: list[int],
    device: torch.device,
    fp16: bool,
) -> torch.Tensor:
    images = images.to(device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=fp16 and device.type == "cuda"):
            features = image_encoder(images)
            features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return pool_image_features(features.float(), image_counts)


def class_weights(train_examples: list[Example], device: torch.device) -> torch.Tensor:
    counts = label_distribution(train_examples)
    total = sum(counts.values())
    weights = [
        total / (len(LABEL_NAMES) * max(1, counts[label_name]))
        for label_name in LABEL_NAMES
    ]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def forward_logits(
    text_model: torch.nn.Module,
    image_encoder: torch.nn.Module,
    fusion_model: FusionClassifier,
    batch: dict[str, object],
    device: torch.device,
    fp16: bool,
) -> torch.Tensor:
    images = batch.pop("images")
    image_counts = batch.pop("image_counts")
    batch.pop("tweet_ids", None)
    text_inputs = {
        key: value.to(device)
        for key, value in batch.items()
        if key != "labels"
    }
    with torch.amp.autocast("cuda", enabled=fp16 and device.type == "cuda"):
        text_outputs = text_model(**text_inputs)
        text_features = pool_text_features(text_outputs, text_inputs["attention_mask"])
    image_features = encode_images(image_encoder, images, image_counts, device, fp16)
    with torch.amp.autocast("cuda", enabled=fp16 and device.type == "cuda"):
        return fusion_model(text_features, image_features)


def evaluate(
    text_model: torch.nn.Module,
    image_encoder: torch.nn.Module,
    fusion_model: FusionClassifier,
    dataloader: DataLoader,
    device: torch.device,
    fp16: bool,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    text_model.eval()
    image_encoder.eval()
    fusion_model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    predictions: list[dict[str, object]] = []
    with torch.no_grad():
        for raw_batch in tqdm(dataloader, desc="Evaluating", leave=False):
            batch = dict(raw_batch)
            tweet_ids = list(batch["tweet_ids"])
            labels = batch["labels"].to(device)
            logits = forward_logits(text_model, image_encoder, fusion_model, batch, device, fp16)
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
    torch.manual_seed(args.seed)
    device = resolve_device(args.device)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.text_model_name)
    text_model = AutoModel.from_pretrained(args.text_model_name).to(device)
    tokenizer_length = len(tokenizer)
    embedding_length = text_model.get_input_embeddings().weight.shape[0]
    resized_token_embeddings = tokenizer_length != embedding_length
    if resized_token_embeddings:
        text_model.resize_token_embeddings(tokenizer_length)
        print(f"Resized token embeddings: model={embedding_length} tokenizer={tokenizer_length}")
    effective_max_length, model_usable_max_length = resolve_max_length(args.max_length, text_model)
    if effective_max_length != args.max_length:
        print(f"Adjusted max_length: requested={args.max_length} effective={effective_max_length}")

    image_encoder, image_preprocess, image_dim = load_image_encoder(args, device)
    image_encoder.eval()
    for parameter in image_encoder.parameters():
        parameter.requires_grad = False

    text_dim = int(getattr(text_model.config, "hidden_size"))
    fusion_model = FusionClassifier(
        text_dim=text_dim,
        image_dim=image_dim,
        hidden_dim=args.hidden_dim,
        dropout=args.dropout,
        fusion=args.fusion,
    ).to(device)

    examples = [example for example in read_index(args.index) if has_existing_image(example, args.data_root)]
    train_examples = filter_split(examples, "train", args.max_train_examples)
    val_examples = filter_split(examples, "val", args.max_val_examples)
    test_examples = filter_split(examples, "test", args.max_test_examples)

    train_dataset = TextImageDataset(
        train_examples,
        args.data_root,
        tokenizer,
        image_preprocess,
        args.input_mode,
        effective_max_length,
        args.max_images_per_example,
    )
    val_dataset = TextImageDataset(
        val_examples,
        args.data_root,
        tokenizer,
        image_preprocess,
        args.input_mode,
        effective_max_length,
        args.max_images_per_example,
    )
    test_dataset = TextImageDataset(
        test_examples,
        args.data_root,
        tokenizer,
        image_preprocess,
        args.input_mode,
        effective_max_length,
        args.max_images_per_example,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": text_model.parameters(), "lr": args.learning_rate},
            {"params": fusion_model.parameters(), "lr": args.head_learning_rate},
        ],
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
    weights = class_weights(train_examples, device) if args.class_weight == "balanced" else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)

    config = vars(args).copy()
    config["index"] = str(config["index"])
    config["data_root"] = str(config["data_root"])
    config["output_dir"] = str(config["output_dir"])
    config["device_resolved"] = str(device)
    config["text_dim"] = text_dim
    config["image_dim"] = image_dim
    config["tokenizer_length"] = tokenizer_length
    config["embedding_length_before_resize"] = embedding_length
    config["resized_token_embeddings"] = resized_token_embeddings
    config["effective_max_length"] = effective_max_length
    config["model_usable_max_length"] = model_usable_max_length
    config["train_examples"] = len(train_examples)
    config["val_examples"] = len(val_examples)
    config["test_examples"] = len(test_examples)
    config["train_label_distribution"] = label_distribution(train_examples)
    config["class_weights"] = weights.detach().cpu().tolist() if weights is not None else None
    (args.output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    best_macro_f1 = -1.0
    best_dir = args.output_dir / "best_model"
    best_fusion_path = best_dir / "fusion_classifier.pt"
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(1, args.epochs + 1):
        text_model.train()
        fusion_model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for step, raw_batch in enumerate(progress, start=1):
            batch = dict(raw_batch)
            labels = batch["labels"].to(device)
            logits = forward_logits(text_model, image_encoder, fusion_model, batch, device, args.fp16)
            loss = loss_fn(logits.float(), labels) / args.gradient_accumulation_steps
            scaler.scale(loss).backward()
            running_loss += loss.item() * args.gradient_accumulation_steps
            if step % args.gradient_accumulation_steps == 0 or step == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            progress.set_postfix(loss=f"{running_loss / step:.4f}")

        val_metrics, _ = evaluate(text_model, image_encoder, fusion_model, val_loader, device, args.fp16)
        write_metrics(args.output_dir / f"val_metrics_epoch{epoch}.json", val_metrics)
        print(
            f"Epoch {epoch}: val macro_f1={val_metrics['macro_f1']:.4f} "
            f"weighted_f1={val_metrics['weighted_f1']:.4f}"
        )
        if float(val_metrics["macro_f1"]) > best_macro_f1:
            best_macro_f1 = float(val_metrics["macro_f1"])
            best_dir.mkdir(parents=True, exist_ok=True)
            text_model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            torch.save(fusion_model.state_dict(), best_fusion_path)

    text_model = AutoModel.from_pretrained(best_dir).to(device)
    fusion_model.load_state_dict(torch.load(best_fusion_path, map_location=device))
    test_metrics, test_predictions = evaluate(text_model, image_encoder, fusion_model, test_loader, device, args.fp16)
    write_metrics(args.output_dir / "test_metrics.json", test_metrics)
    write_predictions(args.output_dir / "test_predictions.csv", test_predictions)
    print(f"Best validation macro F1: {best_macro_f1:.4f}")
    print(f"Test macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Test weighted F1: {test_metrics['weighted_f1']:.4f}")
    print(f"Wrote outputs to: {args.output_dir}")


if __name__ == "__main__":
    main()
