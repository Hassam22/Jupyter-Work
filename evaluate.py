from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import build_datasets, set_global_seed
from model import ModelConfig, create_model

try:
    from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision, MulticlassRecall, MulticlassConfusionMatrix
except Exception as exc:  # pragma: no cover
    raise RuntimeError("torchmetrics is required. Install with: pip install torchmetrics") from exc


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], normalize: bool = True, figsize=(8, 6), out_path: Path | None = None):
    if normalize:
        cm = cm.astype(float)
        row_sums = cm.sum(axis=1, keepdims=True) + 1e-12
        cm = cm / row_sums

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]), xticklabels=class_names, yticklabels=class_names, ylabel='True label', xlabel='Predicted label', title='Confusion Matrix')
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right', rotation_mode='anchor')

    fmt = '.2f' if normalize else 'd'
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()

    if out_path is not None:
        fig.savefig(out_path, dpi=150, bbox_inches='tight')
    return fig


def evaluate(dataset_root: str, best_model_path: str, backbone: str, image_size: int, batch_size: int, workers: int, seed: int):
    set_global_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load datasets
    _, _, test_ds, class_names = build_datasets(dataset_root=dataset_root, image_size=image_size, seed=seed, first_n_classes=10, enforce_resplit=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)

    # Load model
    model = create_model(ModelConfig(backbone=backbone, num_classes=len(class_names), pretrained=False))
    ckpt = torch.load(best_model_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])  # type: ignore[arg-type]
    model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss()

    acc_metric = MulticlassAccuracy(num_classes=len(class_names)).to(device)
    f1_metric = MulticlassF1Score(num_classes=len(class_names), average="macro").to(device)
    prec_metric = MulticlassPrecision(num_classes=len(class_names), average="macro").to(device)
    rec_metric = MulticlassRecall(num_classes=len(class_names), average="macro").to(device)
    cm_metric = MulticlassConfusionMatrix(num_classes=len(class_names)).to(device)

    total_loss = 0.0
    total_count = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)
            total_count += labels.size(0)

            acc_metric.update(logits, labels)
            f1_metric.update(logits, labels)
            prec_metric.update(logits, labels)
            rec_metric.update(logits, labels)
            cm_metric.update(logits, labels)

    avg_loss = total_loss / max(1, total_count)
    acc = acc_metric.compute().item() * 100.0
    f1 = f1_metric.compute().item() * 100.0
    prec = prec_metric.compute().item() * 100.0
    rec = rec_metric.compute().item() * 100.0
    cm = cm_metric.compute().cpu().numpy()

    # Print metrics
    print("\n==== Test Set Performance ====")
    print(f"Loss: {avg_loss:.4f}")
    print(f"Accuracy: {acc:.2f}%")
    print(f"Precision: {prec:.2f}%")
    print(f"Recall: {rec:.2f}%")
    print(f"F1 Score: {f1:.2f}%")

    # Save confusion matrix
    out_dir = Path(best_model_path).parent
    fig = plot_confusion_matrix(cm, class_names, normalize=True, out_path=out_dir / "confusion_matrix.png")
    print(f"Saved confusion matrix to: {out_dir / 'confusion_matrix.png'}")
    plt.show(block=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, required=True)
    parser.add_argument("--best-model-path", type=str, default="D:/Thesis-I/Dataset/models/best_model.pth")
    parser.add_argument("--backbone", type=str, default="convnext_tiny", choices=[
        "efficientnetv2_s", "convnext_tiny", "swin_tiny_patch4_window7_224", "vit_base_patch16_224"
    ])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.dataset_root = args.dataset_root.replace("\\", "/")
    args.best_model_path = args.best_model_path.replace("\\", "/")

    evaluate(
        dataset_root=args.dataset_root,
        best_model_path=args.best_model_path,
        backbone=args.backbone,
        image_size=args.image_size,
        batch_size=args.batch_size,
        workers=args.workers,
        seed=args.seed,
    )
