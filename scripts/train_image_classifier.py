#!/usr/bin/env python3
"""Train/evaluate a frozen image encoder plus linear classifier."""

from __future__ import annotations

import argparse
import csv
import json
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hs_benchmark.data import LABEL_NAMES, Example, filter_split, read_index
from hs_benchmark.metrics import compute_metrics, write_metrics


class ClipImageEncoder(torch.nn.Module):
    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.model.encode_image(images)


class ImageClassificationDataset(Dataset):
    def __init__(
        self,
        examples: list[Example],
        data_root: Path,
        preprocess: object,
        max_images_per_example: int,
    ) -> None:
        self.examples = examples
        self.data_root = data_root
        self.preprocess = preprocess
        self.max_images_per_example = max_images_per_example

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict[str, object]:
        example = self.examples[idx]
        tensors: list[torch.Tensor] = []
        for image_path in example.image_paths[: self.max_images_per_example]:
            with Image.open(self.data_root / image_path) as image:
                tensors.append(self.preprocess(image.convert("RGB")))
        if not tensors:
            raise RuntimeError(f"No readable images for tweet_id={example.tweet_id}")
        return {
            "images": torch.stack(tensors),
            "label": torch.tensor(example.label, dtype=torch.long),
            "tweet_id": example.tweet_id,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=Path("data/processed/dataset_index_v2.csv"))
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=Path("results/image_clip"))
    parser.add_argument("--encoder", choices=["open_clip", "torchvision", "timm"], default="open_clip")
    parser.add_argument("--model-name", default="ViT-B-32")
    parser.add_argument("--pretrained", default="laion2b_s34b_b79k")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--max-images-per-example", type=int, default=1)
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
        raise SystemExit(
            "Unsupported torchvision model. Use one of: resnet50, efficientnet_b0, vit_b_16."
        )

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
    if args.encoder == "open_clip":
        return load_open_clip_encoder(args.model_name, args.pretrained, device)
    if args.encoder == "torchvision":
        return load_torchvision_encoder(args.model_name, args.pretrained, device)
    if args.encoder == "timm":
        return load_timm_encoder(args.model_name, args.pretrained, device)
    raise ValueError(f"Unsupported encoder: {args.encoder}")


def has_existing_image(example: Example, data_root: Path) -> bool:
    return any((data_root / image_path).is_file() for image_path in example.image_paths)


def collate_batch(batch: list[dict[str, object]]) -> dict[str, object]:
    image_counts = [item["images"].shape[0] for item in batch]
    return {
        "images": torch.cat([item["images"] for item in batch], dim=0),
        "image_counts": image_counts,
        "labels": torch.stack([item["label"] for item in batch]),
        "tweet_ids": [str(item["tweet_id"]) for item in batch],
    }


def pool_image_features(features: torch.Tensor, image_counts: list[int]) -> torch.Tensor:
    pooled: list[torch.Tensor] = []
    start = 0
    for count in image_counts:
        end = start + count
        pooled.append(features[start:end].mean(dim=0))
        start = end
    return torch.stack(pooled)


def encode_examples(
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


def evaluate(
    image_encoder: torch.nn.Module,
    classifier: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    fp16: bool,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    image_encoder.eval()
    classifier.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    predictions: list[dict[str, object]] = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", leave=False):
            labels = batch["labels"].to(device)
            features = encode_examples(image_encoder, batch["images"], batch["image_counts"], device, fp16)
            logits = classifier(features)
            preds = logits.argmax(dim=-1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            for tweet_id, label, pred in zip(batch["tweet_ids"], labels.cpu().tolist(), preds.cpu().tolist()):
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

    image_encoder, preprocess, feature_dim = load_image_encoder(args, device)
    image_encoder.eval()
    for parameter in image_encoder.parameters():
        parameter.requires_grad = False

    classifier = torch.nn.Linear(int(feature_dim), len(LABEL_NAMES)).to(device)

    examples = [example for example in read_index(args.index) if has_existing_image(example, args.data_root)]
    train_examples = filter_split(examples, "train", args.max_train_examples)
    val_examples = filter_split(examples, "val", args.max_val_examples)
    test_examples = filter_split(examples, "test", args.max_test_examples)

    train_dataset = ImageClassificationDataset(
        train_examples,
        args.data_root,
        preprocess,
        args.max_images_per_example,
    )
    val_dataset = ImageClassificationDataset(
        val_examples,
        args.data_root,
        preprocess,
        args.max_images_per_example,
    )
    test_dataset = ImageClassificationDataset(
        test_examples,
        args.data_root,
        preprocess,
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
        classifier.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min((step + 1) / max(1, warmup_steps), 1.0)
        if step < warmup_steps
        else max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps)),
    )

    config = vars(args).copy()
    config["index"] = str(config["index"])
    config["data_root"] = str(config["data_root"])
    config["output_dir"] = str(config["output_dir"])
    config["device_resolved"] = str(device)
    config["feature_dim"] = int(feature_dim)
    config["train_examples"] = len(train_examples)
    config["val_examples"] = len(val_examples)
    config["test_examples"] = len(test_examples)
    (args.output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    best_macro_f1 = -1.0
    best_path = args.output_dir / "best_classifier.pt"
    loss_fn = torch.nn.CrossEntropyLoss()
    for epoch in range(1, args.epochs + 1):
        classifier.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for step, batch in enumerate(progress, start=1):
            labels = batch["labels"].to(device)
            features = encode_examples(
                image_encoder,
                batch["images"],
                batch["image_counts"],
                device,
                args.fp16,
            )
            logits = classifier(features)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            running_loss += loss.item()
            progress.set_postfix(loss=f"{running_loss / step:.4f}")

        val_metrics, _ = evaluate(image_encoder, classifier, val_loader, device, args.fp16)
        write_metrics(args.output_dir / f"val_metrics_epoch{epoch}.json", val_metrics)
        print(
            f"Epoch {epoch}: val macro_f1={val_metrics['macro_f1']:.4f} "
            f"weighted_f1={val_metrics['weighted_f1']:.4f}"
        )
        if float(val_metrics["macro_f1"]) > best_macro_f1:
            best_macro_f1 = float(val_metrics["macro_f1"])
            torch.save(classifier.state_dict(), best_path)

    classifier.load_state_dict(torch.load(best_path, map_location=device))
    test_metrics, test_predictions = evaluate(image_encoder, classifier, test_loader, device, args.fp16)
    write_metrics(args.output_dir / "test_metrics.json", test_metrics)
    write_predictions(args.output_dir / "test_predictions.csv", test_predictions)
    print(f"Best validation macro F1: {best_macro_f1:.4f}")
    print(f"Test macro F1: {test_metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
