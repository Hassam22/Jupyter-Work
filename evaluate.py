import os
import argparse

import torch
from torch.cuda.amp import autocast

from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision, MulticlassRecall, ConfusionMatrix

import matplotlib.pyplot as plt
import seaborn as sns

from dataset import build_dataloaders
from model import create_model, move_to_device


def main():
    parser = argparse.ArgumentParser(description="Evaluate best checkpoint on test set and plot confusion matrix")
    parser.add_argument("--data_root", type=str, required=True, help="Path to dataset root (e.g., D:/Thesis-I/Dataset)")
    parser.add_argument("--classification_subdir", type=str, default="classification")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pth")
    parser.add_argument("--splits_cache", type=str, required=False, default=None, help="Path to splits_10cls.json (optional)")
    parser.add_argument("--img_size", type=int, default=None, help="Override image size if needed")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision")

    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu")

    model_name = ckpt.get("model_name")
    num_classes = int(ckpt.get("num_classes"))
    classes = ckpt.get("classes", None)
    image_size = int(ckpt.get("image_size", 320)) if args.img_size is None else args.img_size

    model = create_model(model_name=model_name, num_classes=num_classes, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model, device = move_to_device(model)

    # Rebuild loaders using cached splits if provided; otherwise a new stratified split will be created
    loaders, classes_infer, _ = build_dataloaders(
        dataset_root=args.data_root,
        classification_subdir=args.classification_subdir,
        first_n_classes=10,
        image_size=image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        splits_cache_path=args.splits_cache,
        pin_memory=True,
    )

    # Metrics
    acc_metric = MulticlassAccuracy(num_classes=num_classes, average="micro").to(device)
    f1_metric = MulticlassF1Score(num_classes=num_classes, average="macro").to(device)
    prec_metric = MulticlassPrecision(num_classes=num_classes, average="macro").to(device)
    rec_metric = MulticlassRecall(num_classes=num_classes, average="macro").to(device)
    cm_metric = ConfusionMatrix(num_classes=num_classes, task="multiclass").to(device)

    model.eval()
    with torch.no_grad():
        for images, targets in loaders["test"]:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with autocast(enabled=(not args.no_amp) and torch.cuda.is_available()):
                outputs = model(images)
                preds_soft = torch.softmax(outputs, dim=1)
                preds_hard = torch.argmax(outputs, dim=1)

            acc_metric.update(preds_soft, targets)
            f1_metric.update(preds_soft, targets)
            prec_metric.update(preds_soft, targets)
            rec_metric.update(preds_soft, targets)
            cm_metric.update(preds_hard, targets)

    acc = acc_metric.compute().item()
    f1 = f1_metric.compute().item()
    precision = prec_metric.compute().item()
    recall = rec_metric.compute().item()
    cm = cm_metric.compute().cpu().numpy()

    print(f"Test Accuracy: {acc*100:.2f}%")
    print(f"Test Precision (macro): {precision*100:.2f}%")
    print(f"Test Recall (macro): {recall*100:.2f}%")
    print(f"Test F1 (macro): {f1*100:.2f}%")

    # Confusion matrix plot
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix (Test)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()

    # Save next to checkpoint by default
    out_dir = os.path.dirname(args.checkpoint)
    cm_path = os.path.join(out_dir, "confusion_matrix_test.png")
    plt.savefig(cm_path)
    plt.close()


if __name__ == "__main__":
    main()
