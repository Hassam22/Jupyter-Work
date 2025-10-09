import os
import time
import json
import argparse
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, SequentialLR, LinearLR
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision, MulticlassRecall

import matplotlib.pyplot as plt

from dataset import build_dataloaders
from model import create_model, move_to_device

try:
    from timm.loss import SoftTargetCrossEntropy, LabelSmoothingCrossEntropy
    from timm.data import Mixup
except Exception:
    SoftTargetCrossEntropy = None
    LabelSmoothingCrossEntropy = None
    Mixup = None


def verify_cuda() -> None:
    print("===== CUDA / Environment Check =====")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Total GPU Memory: {total_mem:.2f} GB")
    print("====================================")


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: GradScaler,
    criterion,
    device: torch.device,
    mixup_fn,
    use_amp: bool = True,
    grad_clip_norm: float = 1.0,
) -> float:
    model.train()
    running_loss = 0.0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if mixup_fn is not None:
            images, targets = mixup_fn(images, targets)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=use_amp):
            outputs = model(images)
            loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        if grad_clip_norm is not None and grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * images.size(0)

    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss


def evaluate_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    num_classes: int,
    use_amp: bool = True,
) -> Tuple[float, float, float, float]:
    model.eval()

    acc_metric = MulticlassAccuracy(num_classes=num_classes, average="micro").to(device)
    f1_metric = MulticlassF1Score(num_classes=num_classes, average="macro").to(device)
    prec_metric = MulticlassPrecision(num_classes=num_classes, average="macro").to(device)
    rec_metric = MulticlassRecall(num_classes=num_classes, average="macro").to(device)

    running_loss = 0.0

    # Use standard CE for eval loss (targets are hard labels)
    ce_criterion = nn.CrossEntropyLoss().to(device)

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast(enabled=use_amp):
                outputs = model(images)
                loss = ce_criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            preds = torch.softmax(outputs, dim=1)

            acc_metric.update(preds, targets)
            f1_metric.update(preds, targets)
            prec_metric.update(preds, targets)
            rec_metric.update(preds, targets)

    avg_loss = running_loss / len(loader.dataset)
    acc = acc_metric.compute().item()
    f1 = f1_metric.compute().item()
    precision = prec_metric.compute().item()
    recall = rec_metric.compute().item()

    return avg_loss, acc, precision, recall, f1


def plot_curves(history: Dict[str, list], save_path: str) -> None:
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.subplot(2, 1, 1)
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.5)

    plt.subplot(2, 1, 2)
    plt.plot(epochs, history["val_acc"], label="Val Acc")
    plt.plot(epochs, history["val_f1"], label="Val F1")
    plt.xlabel("Epoch")
    plt.ylabel("Metric")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.5)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train pest classifier (first 10 classes) with PyTorch+timm")
    parser.add_argument("--data_root", type=str, required=True, help="Path to dataset root (e.g., D:/Thesis-I/Dataset)")
    parser.add_argument("--classification_subdir", type=str, default="classification", help="Subdir containing train/val/test")
    parser.add_argument("--output_dir", type=str, default=None, help="Directory to save models/logs (default: <data_root>/models)")

    parser.add_argument("--model_name", type=str, default="convnextv2_base", help="Backbone: convnextv2_base|convnextv2_large|efficientnetv2_m|efficientnetv2_l|swin_base|vit_base")
    parser.add_argument("--img_size", type=int, default=320)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--warmup_epochs", type=int, default=5)

    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)

    parser.add_argument("--mixup", type=float, default=0.2, help="mixup alpha (0 to disable)")
    parser.add_argument("--cutmix", type=float, default=1.0, help="cutmix alpha (0 to disable)")
    parser.add_argument("--mixup_prob", type=float, default=0.6, help="probability to apply mixup/cutmix")
    parser.add_argument("--label_smoothing", type=float, default=0.1)

    parser.add_argument("--patience", type=int, default=10, help="EarlyStopping patience (epochs)")
    parser.add_argument("--grad_clip_norm", type=float, default=1.0)
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision")

    args = parser.parse_args()

    # Resolve output directory default
    if args.output_dir is None:
        args.output_dir = os.path.join(args.data_root, "models")
    os.makedirs(args.output_dir, exist_ok=True)

    # CUDA check
    verify_cuda()

    # Build data
    splits_cache = os.path.join(args.output_dir, "splits_10cls.json")
    loaders, classes, class_to_idx = build_dataloaders(
        dataset_root=args.data_root,
        classification_subdir=args.classification_subdir,
        first_n_classes=10,
        image_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        splits_cache_path=splits_cache,
        seed=args.seed,
        pin_memory=True,
    )

    num_classes = len(classes)

    # Create model
    model = create_model(
        model_name=args.model_name,
        num_classes=num_classes,
        pretrained=True,
        drop_rate=0.0,
        drop_path_rate=0.2,
    )
    model, device = move_to_device(model)

    # Loss / Optimizer / Scheduler / Mixup
    use_mixup = (args.mixup > 0 or args.cutmix > 0) and Mixup is not None and SoftTargetCrossEntropy is not None

    if use_mixup:
        mixup_fn = Mixup(
            mixup_alpha=args.mixup if args.mixup > 0 else 0.0,
            cutmix_alpha=args.cutmix if args.cutmix > 0 else 0.0,
            prob=args.mixup_prob,
            label_smoothing=args.label_smoothing,
            num_classes=num_classes,
        )
        criterion = SoftTargetCrossEntropy()
    else:
        mixup_fn = None
        # Fallback to label smoothing CE if available
        if LabelSmoothingCrossEntropy is not None and args.label_smoothing > 0:
            criterion = LabelSmoothingCrossEntropy(smoothing=args.label_smoothing)
        else:
            criterion = nn.CrossEntropyLoss()

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Warmup + Cosine schedule
    main_scheduler = CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - args.warmup_epochs))
    if args.warmup_epochs > 0:
        warmup_scheduler = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=args.warmup_epochs)
        scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[args.warmup_epochs])
    else:
        scheduler = main_scheduler

    scaler = GradScaler(enabled=(not args.no_amp) and torch.cuda.is_available())

    # TensorBoard
    run_name = f"{args.model_name}_sz{args.img_size}_bs{args.batch_size}_lr{args.lr}"
    writer = SummaryWriter(log_dir=os.path.join("runs", run_name))

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_precision": [], "val_recall": [], "val_f1": []}

    best_val_f1 = -1.0
    best_epoch = -1
    epochs_no_improve = 0

    print(f"Classes (10): {classes}")

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()

        train_loss = train_one_epoch(
            model=model,
            loader=loaders["train"],
            optimizer=optimizer,
            scaler=scaler,
            criterion=criterion,
            device=device,
            mixup_fn=mixup_fn,
            use_amp=(not args.no_amp) and torch.cuda.is_available(),
            grad_clip_norm=args.grad_clip_norm,
        )

        val_loss, val_acc, val_precision, val_recall, val_f1 = evaluate_epoch(
            model=model,
            loader=loaders["val"],
            device=device,
            num_classes=num_classes,
            use_amp=(not args.no_amp) and torch.cuda.is_available(),
        )

        scheduler.step()

        # Logging
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_precision"].append(val_precision)
        history["val_recall"].append(val_recall)
        history["val_f1"].append(val_f1)

        writer.add_scalar("Loss/Train", train_loss, epoch)
        writer.add_scalar("Loss/Val", val_loss, epoch)
        writer.add_scalar("Metrics/Val_Acc", val_acc, epoch)
        writer.add_scalar("Metrics/Val_Precision", val_precision, epoch)
        writer.add_scalar("Metrics/Val_Recall", val_recall, epoch)
        writer.add_scalar("Metrics/Val_F1", val_f1, epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]["lr"], epoch)

        elapsed = time.time() - epoch_start
        print(
            f"Epoch {epoch:03d}/{args.epochs} | TrainLoss {train_loss:.4f} | ValLoss {val_loss:.4f} | ValAcc {val_acc*100:.2f}% | ValF1 {val_f1*100:.2f}% | {elapsed:.1f}s"
        )

        # Checkpointing
        is_best = val_f1 > best_val_f1
        if is_best:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0

            best_path = os.path.join(args.output_dir, "best_model.pth")
            ckpt = {
                "model_name": args.model_name,
                "state_dict": model.state_dict(),
                "num_classes": num_classes,
                "classes": classes,
                "class_to_idx": class_to_idx,
                "image_size": args.img_size,
                "val_f1": best_val_f1,
                "epoch": epoch,
            }
            torch.save(ckpt, best_path)
        else:
            epochs_no_improve += 1

        # Early stopping
        if epochs_no_improve >= args.patience:
            print(
                f"Early stopping at epoch {epoch} after {epochs_no_improve} epochs without improvement (best epoch {best_epoch}, best F1 {best_val_f1*100:.2f}%)."
            )
            break

    # Save curves
    curves_path = os.path.join(args.output_dir, "training_curves.png")
    plot_curves(history, curves_path)
    writer.close()

    # Final evaluation on test set
    print("\nEvaluating on TEST set with the best checkpoint...")
    best_ckpt_path = os.path.join(args.output_dir, "best_model.pth")
    if not os.path.isfile(best_ckpt_path):
        print("Best checkpoint not found. Exiting.")
        return

    # Reload best model for test evaluation
    ckpt = torch.load(best_ckpt_path, map_location="cpu")
    model = create_model(
        model_name=ckpt["model_name"],
        num_classes=ckpt["num_classes"],
        pretrained=False,
        drop_rate=0.0,
        drop_path_rate=0.2,
    )
    model.load_state_dict(ckpt["state_dict"])
    model, device = move_to_device(model)

    from torchmetrics.classification import ConfusionMatrix

    test_loss, test_acc, test_precision, test_recall, test_f1 = evaluate_epoch(
        model=model,
        loader=loaders["test"],
        device=device,
        num_classes=num_classes,
        use_amp=(not args.no_amp) and torch.cuda.is_available(),
    )

    print(
        f"TEST: Acc {test_acc*100:.2f}% | Precision {test_precision*100:.2f}% | Recall {test_recall*100:.2f}% | F1 {test_f1*100:.2f}%"
    )

    # Confusion matrix
    cm_metric = ConfusionMatrix(num_classes=num_classes, task="multiclass").to(device)
    model.eval()
    with torch.no_grad():
        for images, targets in loaders["test"]:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with autocast(enabled=(not args.no_amp) and torch.cuda.is_available()):
                outputs = model(images)
                preds = torch.argmax(outputs, dim=1)
            cm_metric.update(preds, targets)
    cm = cm_metric.compute().cpu().numpy()

    # Plot confusion matrix
    import seaborn as sns

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix (Test)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    cm_path = os.path.join(args.output_dir, "confusion_matrix_test.png")
    plt.savefig(cm_path)
    plt.close()


if __name__ == "__main__":
    main()
