from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset

# Albumentations for advanced augmentations
try:
    import albumentations as A
    from albumentations.pytorch import ToTensorV2
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "Albumentations is required. Install with: pip install albumentations[imgaug]"
    ) from exc


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class Sample:
    path: Path
    label: int


class PestImageDataset(Dataset):
    """Generic image dataset for IP102-like folder structure.

    - Expects images on disk, given as a list of (path, label)
    - Applies Albumentations transform that returns a dict with key 'image'
    """

    def __init__(self, samples: Sequence[Sample], transform: Optional[Callable] = None):
        self.samples: List[Sample] = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        # Read using OpenCV, convert BGR->RGB
        image = cv2.imread(str(sample.path))
        if image is None:
            raise FileNotFoundError(f"Failed to read image: {sample.path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if self.transform is not None:
            augmented = self.transform(image=image)
            image = augmented["image"]
        else:
            # Minimal default: convert to tensor, normalized
            image = A.Compose(
                [A.Resize(224, 224), A.Normalize(IMAGENET_MEAN, IMAGENET_STD), ToTensorV2()]
            )(image=image)["image"]

        label = sample.label
        return image, label


def _read_classes_txt(dataset_root: Path) -> Optional[List[str]]:
    classes_txt = dataset_root / "classes.txt"
    if classes_txt.exists():
        lines = [ln.strip() for ln in classes_txt.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            return lines
    return None


def _gather_all_images(dataset_root: Path, use_subdirs: Optional[List[str]] = None) -> List[Path]:
    """Collect all images from the classification folder.

    If `use_subdirs` is provided (e.g., ["train", "val", "test"]) then only gather from those.
    Otherwise, gather from all subdirectories under classification.
    """
    classification_root = dataset_root / "classification"
    if not classification_root.exists():
        raise FileNotFoundError(f"classification directory not found at: {classification_root}")

    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    image_paths: List[Path] = []

    if use_subdirs:
        for sub in use_subdirs:
            sub_dir = classification_root / sub
            if sub_dir.exists():
                for cls_dir in sub_dir.iterdir():
                    if cls_dir.is_dir():
                        for p in cls_dir.rglob("*"):
                            if p.suffix.lower() in image_exts:
                                image_paths.append(p)
    else:
        # gather from entire tree
        for p in classification_root.rglob("*"):
            if p.suffix.lower() in image_exts:
                image_paths.append(p)

    return image_paths


def _class_from_path(p: Path) -> str:
    """Assumes layout: classification/<split>/<class_id>/<image> or classification/<class_id>/<image>"""
    parts = p.parts
    # find the segment 'classification' and take next part as either split or class id
    if "classification" in parts:
        idx = parts.index("classification")
        # if next is split and then class
        if idx + 2 < len(parts) and parts[idx + 1] in {"train", "val", "test"}:
            return parts[idx + 2]
        elif idx + 1 < len(parts):
            return parts[idx + 1]
    # fallback to parent dir name
    return p.parent.name


def _filter_first_n_classes(
    image_paths: List[Path], dataset_root: Path, first_n: int
) -> Tuple[List[Path], List[str]]:
    """Filter images to only include the first N classes, based on classes.txt if available
    or by lexicographic order of class folder names.
    Returns filtered paths and chosen class names list.
    """
    classes_from_txt = _read_classes_txt(dataset_root)

    if classes_from_txt:
        selected = classes_from_txt[:first_n]
    else:
        # derive classes from folder names present in the dataset
        class_names = sorted({ _class_from_path(p) for p in image_paths })
        selected = class_names[:first_n]

    filtered = [p for p in image_paths if _class_from_path(p) in selected]
    return filtered, selected


def _encode_labels(paths: List[Path], class_names: List[str]) -> List[int]:
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    labels = [class_to_idx[_class_from_path(p)] for p in paths]
    return labels


def build_transforms(image_size: int = 224) -> Tuple[Callable, Callable]:
    """Create training and validation/test Albumentations transforms.

    Augmentations are tuned for small insects: moderate geometric and color jitter.
    """
    train_tf = A.Compose(
        [
            A.RandomResizedCrop(height=image_size, width=image_size, scale=(0.7, 1.0), ratio=(0.75, 1.33), p=1.0),
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.05,
                scale_limit=0.1,
                rotate_limit=15,
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.7,
            ),
            A.OneOf(
                [
                    A.RandomBrightnessContrast(p=0.7),
                    A.CLAHE(clip_limit=3.0, p=0.3),
                    A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=15, val_shift_limit=10, p=0.5),
                ],
                p=0.9,
            ),
            A.OneOf([
                A.MotionBlur(blur_limit=3, p=0.3),
                A.GaussianBlur(blur_limit=3, p=0.3),
                A.GaussNoise(var_limit=(5.0, 15.0), p=0.3),
            ], p=0.3),
            A.CoarseDropout(max_holes=3, max_height=image_size // 12, max_width=image_size // 12, p=0.3),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )

    eval_tf = A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ToTensorV2(),
        ]
    )

    return train_tf, eval_tf


def stratified_split(
    paths: List[Path], labels: List[int], seed: int, val_ratio: float = 0.15, test_ratio: float = 0.15
) -> Tuple[List[int], List[int], List[int]]:
    """Return indices for train, val, test stratified by labels."""
    assert 0 < val_ratio < 1 and 0 < test_ratio < 1 and val_ratio + test_ratio < 1

    # First split off test
    splitter1 = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=seed)
    idxs = np.arange(len(paths))
    y = np.array(labels)
    train_val_idx, test_idx = next(splitter1.split(idxs, y))

    # Then split train_val into train and val
    val_adjusted = val_ratio / (1.0 - test_ratio)
    splitter2 = StratifiedShuffleSplit(n_splits=1, test_size=val_adjusted, random_state=seed)
    train_idx, val_idx = next(splitter2.split(train_val_idx, y[train_val_idx]))

    # Map back to absolute indices
    train_abs = train_val_idx[train_idx].tolist()
    val_abs = train_val_idx[val_idx].tolist()
    test_abs = test_idx.tolist()
    return train_abs, val_abs, test_abs


def build_datasets(
    dataset_root: str | Path,
    image_size: int = 224,
    seed: int = 42,
    first_n_classes: int = 10,
    enforce_resplit: bool = True,
) -> Tuple[PestImageDataset, PestImageDataset, PestImageDataset, List[str]]:
    """Build train/val/test datasets with optional enforced 80/15/15 re-split.

    - Reads `classes.txt` when available to decide the first N classes; otherwise uses folder names.
    - If `enforce_resplit` is True, all images across existing splits are combined and re-split stratified 80/15/15.
    - Returns the datasets and the ordered class names list.
    """
    root = Path(dataset_root)
    assert root.exists(), f"Dataset root does not exist: {root}"

    # Gather all images from train/val/test or entire classification folder
    use_subdirs = ["train", "val", "test"]
    all_images = _gather_all_images(root, use_subdirs=use_subdirs)
    if len(all_images) == 0:
        # fallback to entire tree
        all_images = _gather_all_images(root, use_subdirs=None)

    # Filter to first N classes
    filtered_paths, class_names = _filter_first_n_classes(all_images, root, first_n_classes)
    labels = _encode_labels(filtered_paths, class_names)

    # Deterministic shuffle before splitting
    rng = np.random.default_rng(seed)
    idxs = np.arange(len(filtered_paths))
    rng.shuffle(idxs)
    filtered_paths = [filtered_paths[i] for i in idxs]
    labels = [labels[i] for i in idxs]

    # Split
    train_idx, val_idx, test_idx = stratified_split(filtered_paths, labels, seed=seed, val_ratio=0.15, test_ratio=0.15)

    # Transforms
    train_tf, eval_tf = build_transforms(image_size=image_size)

    # Build datasets
    train_samples = [Sample(filtered_paths[i], labels[i]) for i in train_idx]
    val_samples = [Sample(filtered_paths[i], labels[i]) for i in val_idx]
    test_samples = [Sample(filtered_paths[i], labels[i]) for i in test_idx]

    train_ds = PestImageDataset(train_samples, transform=train_tf)
    val_ds = PestImageDataset(val_samples, transform=eval_tf)
    test_ds = PestImageDataset(test_samples, transform=eval_tf)

    return train_ds, val_ds, test_ds, class_names


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
