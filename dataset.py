import os
import json
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

import torch
from torch.utils.data import Dataset, DataLoader

try:
    # Albumentations is preferred for strong augmentations
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "Albumentations is required. Install with: pip install albumentations opencv-python"
    ) from e


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class SplitPaths:
    train: List[str]
    val: List[str]
    test: List[str]


@dataclass
class SplitLabels:
    train: List[int]
    val: List[int]
    test: List[int]


class AlbumentationsImageDataset(Dataset):
    """A simple Dataset to load images by file path and label with Albumentations transforms."""

    def __init__(self, image_paths: List[str], labels: List[int], transform: Optional[A.BasicTransform] = None):
        assert len(image_paths) == len(labels), "image_paths and labels must be same length"
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        img_path = self.image_paths[index]
        label = self.labels[index]

        # Read BGR -> convert to RGB
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            transformed = self.transform(image=image)
            image_tensor = transformed["image"]
        else:
            image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0

        return image_tensor, label


def _list_images_for_class_dirs(base_dir: str, class_dirs: List[str]) -> List[str]:
    supported = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_paths: List[str] = []
    for cd in class_dirs:
        class_dir = os.path.join(base_dir, cd)
        if not os.path.isdir(class_dir):
            continue
        for root, _, files in os.walk(class_dir):
            for fn in files:
                ext = os.path.splitext(fn)[1].lower()
                if ext in supported:
                    image_paths.append(os.path.join(root, fn))
    return image_paths


def _gather_all_images(classification_root: str, allowed_class_names: List[str]) -> Tuple[List[str], List[int], Dict[str, int], List[str]]:
    """Scan train/val/test subfolders and gather all image paths for the first N classes.

    Returns:
        paths: list of image file paths
        labels: list of integer labels aligned with paths
        class_to_idx: mapping of class string to index
        classes: list of class names sorted by key order
    """
    # The dataset structure is expected like: classification/train/<class>/..., val/<class>/..., test/<class>/...
    subdirs = ["train", "val", "test"]

    # Create mapping using allowed_class_names in sorted order
    classes = sorted(allowed_class_names, key=lambda x: (len(x), x))
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

    all_paths: List[str] = []
    all_labels: List[int] = []

    for split in subdirs:
        split_dir = os.path.join(classification_root, split)
        if not os.path.isdir(split_dir):
            # If split not present, skip; we'll still aggregate from others
            continue
        # Only include classes within allowed subset
        image_paths = _list_images_for_class_dirs(split_dir, classes)
        for p in image_paths:
            # class name is parent dir of image; ensure match list
            cls_name = os.path.basename(os.path.dirname(p))
            if cls_name not in class_to_idx:
                continue
            all_paths.append(p)
            all_labels.append(class_to_idx[cls_name])

    if len(all_paths) == 0:
        raise RuntimeError(
            f"No images found under {classification_root} in subfolders train/val/test for classes: {classes}"
        )

    return all_paths, all_labels, class_to_idx, classes


def _read_first_n_classes(dataset_root: str, classification_subdir: str = "classification", n: int = 10) -> List[str]:
    """Derive the first N class folder names from the training split or by reading classes.txt if present.

    Priority:
      1) Use classes.txt at dataset_root to respect canonical ordering if available
      2) Fallback: infer from folders under classification/train and take the first N after sorting numerically/lexicographically
    """
    classes_txt = os.path.join(dataset_root, "classes.txt")
    if os.path.isfile(classes_txt):
        with open(classes_txt, "r", encoding="utf-8") as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]
        # Take first n
        class_names = lines[:n]
        return class_names

    # Fallback from directory listing
    train_dir = os.path.join(dataset_root, classification_subdir, "train")
    if not os.path.isdir(train_dir):
        # If train not present, try val or test directories to discover classes
        for alt in ("val", "test"):
            alt_dir = os.path.join(dataset_root, classification_subdir, alt)
            if os.path.isdir(alt_dir):
                train_dir = alt_dir
                break

    if not os.path.isdir(train_dir):
        raise RuntimeError(
            f"Cannot infer classes: missing classes.txt and no split folders under {os.path.join(dataset_root, classification_subdir)}"
        )

    entries = [d for d in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, d))]
    # Commonly IP102 class folders are numeric strings. We sort by integer if possible; else lexicographically
    def sort_key(x: str):
        try:
            return (0, int(x))
        except Exception:
            return (1, x)

    entries.sort(key=sort_key)
    return entries[:n]


def _make_transforms(image_size: int) -> Tuple[A.BasicTransform, A.BasicTransform]:
    """Create Albumentations transforms for train and eval."""
    train_tfms = A.Compose(
        [
            A.RandomResizedCrop(height=image_size, width=image_size, scale=(0.6, 1.0), ratio=(0.75, 1.33), p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.ShiftScaleRotate(shift_limit=0.09, scale_limit=0.2, rotate_limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.8),
            A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.8),
            A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=12, p=0.5),
            A.CLAHE(clip_limit=(1, 4), tile_grid_size=(8, 8), p=0.2),
            A.Sharpen(alpha=(0.05, 0.15), lightness=(0.8, 1.1), p=0.2),
            A.GaussNoise(var_limit=(5.0, 25.0), p=0.2),
            A.Blur(blur_limit=3, p=0.1),
            A.CoarseDropout(
                max_holes=8,
                max_height=int(0.08 * image_size),
                max_width=int(0.08 * image_size),
                min_holes=2,
                fill_value=None,
                mask_fill_value=None,
                p=0.5,
            ),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )

    eval_tfms = A.Compose(
        [
            A.LongestMaxSize(max_size=image_size),
            A.PadIfNeeded(min_height=image_size, min_width=image_size, border_mode=cv2.BORDER_CONSTANT, value=(0, 0, 0)),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )
    return train_tfms, eval_tfms


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _compute_stratified_splits(
    labels: List[int],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    labels_np = np.array(labels)
    total = train_ratio + val_ratio + test_ratio
    if total > 1.0:
        # Adjust train to fit exact 1.0 while keeping val/test per request
        train_ratio = max(0.0, 1.0 - (val_ratio + test_ratio))
        total = train_ratio + val_ratio + test_ratio
        print(
            f"[dataset] Ratios sum to >1. Adjusting train_ratio to {train_ratio:.3f} to make total=1.0 (val={val_ratio}, test={test_ratio})."
        )

    # First split: train vs (val+test)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_ratio + test_ratio), random_state=seed)
    idx_all = np.arange(len(labels_np))
    train_idx, valtest_idx = next(sss1.split(idx_all, labels_np))

    # Second split: val vs test from the valtest subset
    rel_val_ratio = val_ratio / (val_ratio + test_ratio) if (val_ratio + test_ratio) > 0 else 0.0
    if rel_val_ratio > 0.0:
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=(1.0 - rel_val_ratio), random_state=seed)
        # Here, we split valtest_idx into val and test; but sss2 returns train/test, so map accordingly
        val_sub_idx, test_sub_idx = next(sss2.split(valtest_idx, labels_np[valtest_idx]))
        val_idx = valtest_idx[val_sub_idx]
        test_idx = valtest_idx[test_sub_idx]
    else:
        val_idx = np.array([], dtype=int)
        test_idx = valtest_idx

    return train_idx, val_idx, test_idx


def _save_splits_json(
    save_path: str,
    paths: List[str],
    labels: List[int],
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    test_idx: np.ndarray,
    class_to_idx: Dict[str, int],
    classes: List[str],
    image_size: int,
) -> None:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    payload = {
        "classes": classes,
        "class_to_idx": class_to_idx,
        "image_size": image_size,
        "train": [{"path": paths[i], "label": int(labels[i])} for i in train_idx.tolist()],
        "val": [{"path": paths[i], "label": int(labels[i])} for i in val_idx.tolist()],
        "test": [{"path": paths[i], "label": int(labels[i])} for i in test_idx.tolist()],
    }
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def _load_splits_json(load_path: str) -> Tuple[SplitPaths, SplitLabels, Dict[str, int], List[str], int]:
    with open(load_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    classes: List[str] = data["classes"]
    class_to_idx: Dict[str, int] = {k: int(v) for k, v in data["class_to_idx"].items()}
    image_size: int = int(data.get("image_size", 224))

    def extract(group: str) -> Tuple[List[str], List[int]]:
        entries = data.get(group, [])
        return [e["path"] for e in entries], [int(e["label"]) for e in entries]

    train_p, train_l = extract("train")
    val_p, val_l = extract("val")
    test_p, test_l = extract("test")

    return (
        SplitPaths(train=train_p, val=val_p, test=test_p),
        SplitLabels(train=train_l, val=val_l, test=test_l),
        class_to_idx,
        classes,
        image_size,
    )


def build_dataloaders(
    dataset_root: str,
    classification_subdir: str = "classification",
    first_n_classes: int = 10,
    image_size: int = 320,
    batch_size: int = 32,
    num_workers: int = 4,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    splits_cache_path: Optional[str] = None,
    seed: int = 42,
    pin_memory: bool = True,
) -> Tuple[Dict[str, DataLoader], List[str], Dict[str, int]]:
    """
    Create DataLoaders for train/val/test across the first N classes by re-splitting the available images.

    If `splits_cache_path` exists, it will be loaded to ensure reproducibility between train/eval runs.

    Returns:
        loaders: dict with keys 'train', 'val', 'test'
        classes: list of class names (length = first_n_classes)
        class_to_idx: mapping from class name to index
    """
    _seed_everything(seed)

    classification_root = os.path.join(dataset_root, classification_subdir)
    if not os.path.isdir(classification_root):
        raise RuntimeError(f"classification root does not exist: {classification_root}")

    # Derive first N classes
    allowed_classes = _read_first_n_classes(dataset_root=dataset_root, classification_subdir=classification_subdir, n=first_n_classes)

    if splits_cache_path is not None and os.path.isfile(splits_cache_path):
        split_paths, split_labels, class_to_idx, classes, cached_img_size = _load_splits_json(splits_cache_path)
        # If cached image size differs, we still proceed; transforms will use requested image_size
    else:
        paths, labels, class_to_idx, classes = _gather_all_images(classification_root, allowed_classes)
        train_idx, val_idx, test_idx = _compute_stratified_splits(labels, train_ratio, val_ratio, test_ratio, seed)
        if splits_cache_path is not None:
            _save_splits_json(
                splits_cache_path, paths, labels, train_idx, val_idx, test_idx, class_to_idx, classes, image_size
            )
        split_paths = SplitPaths(
            train=[paths[i] for i in train_idx.tolist()],
            val=[paths[i] for i in val_idx.tolist()],
            test=[paths[i] for i in test_idx.tolist()],
        )
        split_labels = SplitLabels(
            train=[labels[i] for i in train_idx.tolist()],
            val=[labels[i] for i in val_idx.tolist()],
            test=[labels[i] for i in test_idx.tolist()],
        )

    train_tfms, eval_tfms = _make_transforms(image_size)

    train_ds = AlbumentationsImageDataset(split_paths.train, split_labels.train, transform=train_tfms)
    val_ds = AlbumentationsImageDataset(split_paths.val, split_labels.val, transform=eval_tfms)
    test_ds = AlbumentationsImageDataset(split_paths.test, split_labels.test, transform=eval_tfms)

    # Windows note: persistent_workers requires num_workers > 0
    persistent = num_workers > 0

    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
            drop_last=False,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
            drop_last=False,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
            drop_last=False,
        ),
    }

    return loaders, classes, class_to_idx
