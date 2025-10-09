from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import build_datasets, set_global_seed
from model import ModelConfig, create_model, count_trainable_parameters

# Metrics via torchmetrics
try:
    from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision, MulticlassRecall
except Exception as exc:  # pragma: no cover
    raise RuntimeError("torchmetrics is required. Install with: pip install torchmetrics") from exc


def build_dataloaders(dataset_root: str, image_size: int, batch_size: int, num_workers: int, seed: int):
    train_ds, val_ds, test_ds, class_names = build_datasets(
        dataset_root=dataset_root,
        image_size=image_size,
        seed=seed,
        first_n_classes=10,
        enforce_resplit=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )

    return train_loader, val_loader, test_loader, class_names


def evaluate_once(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> Tuple[float, Dict[str, float]]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss()

    acc_metric = MulticlassAccuracy(num_classes=num_classes).to(device)
    f1_metric = MulticlassF1Score(num_classes=num_classes, average="macro").to(device)
    prec_metric = MulticlassPrecision(num_classes=num_classes, average="macro").to(device)
    rec_metric = MulticlassRecall(num_classes=num_classes, average="macro").to(device)

    total_loss = 0.0
    total_count = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = model(images)
            loss = loss_fn(logits, labels)

            total_loss += loss.item() * labels.size(0)
            total_count += labels.size(0)

            acc_metric.update(logits, labels)
            f1_metric.update(logits, labels)
            prec_metric.update(logits, labels)
            rec_metric.update(logits, labels)

    avg_loss = total_loss / max(1, total_count)
    metrics = {
        "accuracy": acc_metric.compute().item() * 100.0,
        "f1": f1_metric.compute().item() * 100.0,
        "precision": prec_metric.compute().item() * 100.0,
        "recall": rec_metric.compute().item() * 100.0,
    }
    # Reset to avoid leakage if called multiple times
    acc_metric.reset(); f1_metric.reset(); prec_metric.reset(); rec_metric.reset()

    return avg_loss, metrics


def train(args):
    set_global_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if device.type == "cuda":
        print(f"CUDA device count: {torch.cuda.device_count()} | name: {torch.cuda.get_device_name(0)}")
        torch.backends.cudnn.benchmark = True

    # Data
    train_loader, val_loader, test_loader, class_names = build_dataloaders(
        dataset_root=args.dataset_root,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.workers,
        seed=args.seed,
    )

    # Model
    model_cfg = ModelConfig(
        backbone=args.backbone,
        num_classes=len(class_names),
        pretrained=True,
        drop_rate=0.2,
        drop_path_rate=0.1,
        freeze_backbone_until=None,
    )
    model = create_model(model_cfg).to(device)
    print(f"Trainable params: {count_trainable_parameters(model):,}")

    # Optimizer & Scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)

    # Loss and AMP
    scaler = GradScaler(enabled=args.amp)
    criterion = nn.CrossEntropyLoss()

    # Logging & checkpoints
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(out_dir / "tb"))

    best_val_f1 = -np.inf
    best_ckpt_path = Path(args.best_model_path)
    best_ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    train_losses = []
    val_losses = []
    val_accs = []

    # Early stopping state
    patience_counter = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        running_count = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")
        for images, labels in pbar:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=args.amp):
                logits = model(images)
                loss = criterion(logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item() * labels.size(0)
            running_count += labels.size(0)

        train_epoch_loss = running_loss / max(1, running_count)
        train_losses.append(train_epoch_loss)

        # Validation
        val_loss, val_metrics = evaluate_once(model, val_loader, device, num_classes=len(class_names))
        val_losses.append(val_loss)
        val_accs.append(val_metrics["accuracy"])  # in percent

        # Scheduler step AFTER validation to use epoch granularity
        scheduler.step()

        # Logging
        writer.add_scalar("Loss/train", train_epoch_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Acc/val", val_metrics["accuracy"], epoch)
        writer.add_scalar("F1/val", val_metrics["f1"], epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]['lr'], epoch)

        print(
            f"Epoch {epoch}: train_loss={train_epoch_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.2f}% | val_f1={val_metrics['f1']:.2f}%"
        )

        # Early stopping and checkpointing based on val F1
        if val_metrics["f1"] > best_val_f1 + 1e-6:
            best_val_f1 = val_metrics["f1"]
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "val_f1": best_val_f1,
                "class_names": class_names,
                "backbone": args.backbone,
                "image_size": args.image_size,
            }, best_ckpt_path)
            print(f"Saved new best model to: {best_ckpt_path}")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch} (no improvement in F1 for {args.patience} epochs)")
                break

    writer.close()

    # Final evaluation on test set with best checkpoint
    if best_ckpt_path.exists():
        ckpt = torch.load(best_ckpt_path, map_location=device)
        model = create_model(ModelConfig(backbone=args.backbone, num_classes=len(class_names), pretrained=False))
        model.load_state_dict(ckpt["model_state"])  # type: ignore[arg-type]
        model.to(device)

    test_loss, test_metrics = evaluate_once(model, test_loader, device, num_classes=len(class_names))
    print("\n==== Final Test Metrics ====")
    print(f"Loss: {test_loss:.4f}")
    print(
        f"Accuracy: {test_metrics['accuracy']:.2f}% | Precision: {test_metrics['precision']:.2f}% | "
        f"Recall: {test_metrics['recall']:.2f}% | F1: {test_metrics['f1']:.2f}%"
    )

    # Plot curves
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(range(1, len(train_losses) + 1), train_losses, label="train")
    ax[0].plot(range(1, len(val_losses) + 1), val_losses, label="val")
    ax[0].set_title("Loss")
    ax[0].legend()

    ax[1].plot(range(1, len(val_accs) + 1), val_accs, label="val acc (%)")
    ax[1].set_title("Validation Accuracy")
    ax[1].legend()

    fig.tight_layout()
    plot_path = Path(args.output_dir) / "training_curves.png"
    fig.savefig(plot_path, dpi=150)
    print(f"Saved training curves to: {plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, required=True, help="Path to dataset root e.g., D:/Thesis-I/Dataset")
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for logs and plots")
    parser.add_argument("--best-model-path", type=str, default="D:/Thesis-I/Dataset/models/best_model.pth", help="Best model checkpoint path (.pth)")
    parser.add_argument("--backbone", type=str, default="convnext_tiny", choices=[
        "efficientnetv2_s", "convnext_tiny", "swin_tiny_patch4_window7_224", "vit_base_patch16_224"
    ])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr", type=float, default=1e-6)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--amp", action="store_true", help="Enable mixed precision training (AMP)")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")

    args = parser.parse_args()

    # Windows path normalization: convert backslashes to forward slashes for torch/cv2 robustness
    args.dataset_root = args.dataset_root.replace("\\", "/")
    args.output_dir = args.output_dir.replace("\\", "/")
    args.best_model_path = args.best_model_path.replace("\\", "/")

    train(args)
