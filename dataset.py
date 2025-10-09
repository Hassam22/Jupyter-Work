#!/usr/bin/env python3
"""
IP102 Pest Classification Dataset Module
Handles data loading, preprocessing, and advanced augmentation for pest image classification
"""

import os
import json
import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import random

class IP102PestDataset(Dataset):
    """
    IP102 Pest Classification Dataset with advanced augmentation
    Supports first 10 classes only with train/val/test splits
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        image_size: int = 224,
        augment: bool = True,
        first_n_classes: int = 10
    ):
        """
        Initialize IP102 dataset
        
        Args:
            data_dir: Path to dataset directory
            split: 'train', 'val', or 'test'
            image_size: Target image size for resizing
            augment: Whether to apply data augmentation
            first_n_classes: Number of classes to use (first N classes)
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.image_size = image_size
        self.augment = augment
        self.first_n_classes = first_n_classes
        
        # Load class names and mappings
        self.class_names = self._load_class_names()
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names[:first_n_classes])}
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}
        
        # Load image paths and labels
        self.samples = self._load_samples()
        
        # Setup augmentation pipeline
        self.transform = self._get_transforms()
        
        print(f"Loaded {len(self.samples)} {split} samples for {len(self.class_names)} classes")
        print(f"Classes: {self.class_names}")
    
    def _load_class_names(self) -> List[str]:
        """Load class names from classes.txt"""
        classes_file = self.data_dir / "classes.txt"
        if not classes_file.exists():
            raise FileNotFoundError(f"Classes file not found: {classes_file}")
        
        with open(classes_file, 'r', encoding='utf-8') as f:
            class_names = [line.strip() for line in f.readlines() if line.strip()]
        
        return class_names[:self.first_n_classes]
    
    def _load_samples(self) -> List[Tuple[str, int]]:
        """Load image paths and labels for the specified split"""
        samples = []
        
        # Load split file
        split_file = self.data_dir / f"{self.split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Split file not found: {split_file}")
        
        with open(split_file, 'r', encoding='utf-8') as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
        
        for line in lines:
            # Parse line: image_path class_id
            parts = line.split()
            if len(parts) >= 2:
                image_path = parts[0]
                class_id = int(parts[1])
                
                # Only include first N classes
                if class_id < self.first_n_classes:
                    full_path = self.data_dir / "classification" / self.split / str(class_id) / image_path
                    if full_path.exists():
                        samples.append((str(full_path), class_id))
        
        return samples
    
    def _get_transforms(self):
        """Get augmentation pipeline based on split and augmentation flag"""
        if self.split == "train" and self.augment:
            # Advanced augmentation for training
            return A.Compose([
                A.Resize(self.image_size, self.image_size),
                A.OneOf([
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.3),
                ], p=0.8),
                A.OneOf([
                    A.RandomRotate90(p=0.5),
                    A.Rotate(limit=45, p=0.5),
                ], p=0.7),
                A.OneOf([
                    A.RandomBrightnessContrast(
                        brightness_limit=0.3,
                        contrast_limit=0.3,
                        p=0.8
                    ),
                    A.HueSaturationValue(
                        hue_shift_limit=20,
                        sat_shift_limit=30,
                        val_shift_limit=20,
                        p=0.8
                    ),
                ], p=0.9),
                A.OneOf([
                    A.GaussNoise(var_limit=(10.0, 50.0), p=0.5),
                    A.GaussianBlur(blur_limit=3, p=0.3),
                    A.MotionBlur(blur_limit=3, p=0.3),
                ], p=0.6),
                A.OneOf([
                    A.ElasticTransform(alpha=1, sigma=50, alpha_affine=50, p=0.5),
                    A.GridDistortion(num_steps=5, distort_limit=0.3, p=0.5),
                    A.OpticalDistortion(distort_limit=0.3, shift_limit=0.05, p=0.5),
                ], p=0.4),
                A.OneOf([
                    A.CoarseDropout(
                        max_holes=8,
                        max_height=32,
                        max_width=32,
                        min_holes=1,
                        min_height=8,
                        min_width=8,
                        fill_value=0,
                        p=0.5
                    ),
                    A.Cutout(
                        num_holes=8,
                        max_h_size=32,
                        max_w_size=32,
                        fill_value=0,
                        p=0.5
                    ),
                ], p=0.3),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
        else:
            # Validation/Test transforms (no augmentation)
            return A.Compose([
                A.Resize(self.image_size, self.image_size),
                A.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                ToTensorV2()
            ])
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get image and label by index"""
        image_path, label = self.samples[idx]
        
        # Load image
        try:
            image = cv2.imread(image_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a black image if loading fails
            image = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        
        # Apply transforms
        transformed = self.transform(image=image)
        image_tensor = transformed["image"]
        
        return image_tensor, label
    
    def get_class_distribution(self) -> Dict[str, int]:
        """Get class distribution in the dataset"""
        class_counts = {}
        for _, label in self.samples:
            class_name = self.idx_to_class[label]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1
        return class_counts


def create_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    first_n_classes: int = 10,
    train_augment: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader, IP102PestDataset]:
    """
    Create train, validation, and test data loaders
    
    Args:
        data_dir: Path to dataset directory
        batch_size: Batch size for data loaders
        num_workers: Number of worker processes
        image_size: Target image size
        first_n_classes: Number of classes to use
        train_augment: Whether to augment training data
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader, class_names)
    """
    
    # Create datasets
    train_dataset = IP102PestDataset(
        data_dir=data_dir,
        split="train",
        image_size=image_size,
        augment=train_augment,
        first_n_classes=first_n_classes
    )
    
    val_dataset = IP102PestDataset(
        data_dir=data_dir,
        split="val",
        image_size=image_size,
        augment=False,
        first_n_classes=first_n_classes
    )
    
    test_dataset = IP102PestDataset(
        data_dir=data_dir,
        split="test",
        image_size=image_size,
        augment=False,
        first_n_classes=first_n_classes
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )
    
    return train_loader, val_loader, test_loader, train_dataset


def visualize_augmentations(dataset: IP102PestDataset, num_samples: int = 8):
    """
    Visualize augmented samples from the dataset
    
    Args:
        dataset: IP102PestDataset instance
        num_samples: Number of samples to visualize
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.ravel()
    
    for i in range(min(num_samples, len(dataset))):
        image, label = dataset[i]
        
        # Denormalize for visualization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        image_vis = image * std + mean
        image_vis = torch.clamp(image_vis, 0, 1)
        
        # Convert to numpy and transpose
        image_np = image_vis.permute(1, 2, 0).numpy()
        
        axes[i].imshow(image_np)
        axes[i].set_title(f"Class: {dataset.idx_to_class[label]}")
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Test dataset loading
    data_dir = r"D:\Thesis-I\Dataset"
    
    try:
        train_loader, val_loader, test_loader, train_dataset = create_data_loaders(
            data_dir=data_dir,
            batch_size=16,
            num_workers=2,
            image_size=224,
            first_n_classes=10
        )
        
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print(f"Test batches: {len(test_loader)}")
        
        # Test a batch
        for images, labels in train_loader:
            print(f"Batch shape: {images.shape}")
            print(f"Labels: {labels}")
            break
            
        # Print class distribution
        print("\nClass distribution:")
        for class_name, count in train_dataset.get_class_distribution().items():
            print(f"{class_name}: {count}")
            
    except Exception as e:
        print(f"Error testing dataset: {e}")
        print("Please check your dataset path and structure.")