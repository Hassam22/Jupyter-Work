"""
IP102 Dataset Module with Advanced Augmentation
Supports first 10 classes only with state-of-the-art augmentation strategies
"""

import os
from pathlib import Path
from typing import Tuple, Optional, List
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


class IP102Dataset(Dataset):
    """
    IP102 Pest Image Dataset for Fine-Grained Classification
    
    Args:
        root_dir: Root directory containing train/val/test folders
        split: 'train', 'val', or 'test'
        num_classes: Number of classes to use (default: 10 for first 10 classes)
        transform: Albumentations transform pipeline
    """
    
    def __init__(
        self, 
        root_dir: str, 
        split: str = 'train',
        num_classes: int = 10,
        transform: Optional[A.Compose] = None
    ):
        self.root_dir = Path(root_dir) / 'classification' / split
        self.split = split
        self.num_classes = num_classes
        self.transform = transform
        
        # Load image paths and labels
        self.samples = []
        self.class_to_idx = {}
        
        # Only use first num_classes (1 to num_classes)
        for class_id in range(1, num_classes + 1):
            class_dir = self.root_dir / str(class_id)
            if not class_dir.exists():
                print(f"Warning: Class directory {class_dir} does not exist, skipping...")
                continue
                
            self.class_to_idx[class_id] = class_id - 1  # Map to 0-indexed
            
            for img_path in class_dir.glob('*.jpg'):
                self.samples.append((str(img_path), class_id - 1))
        
        print(f"{split.upper()} set: {len(self.samples)} images from {num_classes} classes")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        
        # Apply augmentation
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        return image, label


def get_train_transforms(img_size: int = 224) -> A.Compose:
    """
    Advanced Training Augmentation Pipeline
    
    Strategy:
    - Geometric: Random rotation, flip, shift, scale
    - Color: HSV jitter, brightness/contrast, RGB shift
    - Quality: Blur, noise, JPEG compression
    - Cutout/Coarse Dropout for regularization
    
    Args:
        img_size: Target image size (default: 224 for EfficientNetV2)
    
    Returns:
        Albumentations Compose object
    """
    return A.Compose([
        # Resize to slightly larger for random crop
        A.Resize(img_size + 32, img_size + 32),
        A.RandomCrop(img_size, img_size),
        
        # Geometric augmentations
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.3),
        A.ShiftScaleRotate(
            shift_limit=0.1, 
            scale_limit=0.2, 
            rotate_limit=45, 
            border_mode=0, 
            p=0.7
        ),
        A.Perspective(scale=(0.05, 0.1), p=0.3),
        
        # Color augmentations
        A.OneOf([
            A.HueSaturationValue(
                hue_shift_limit=20, 
                sat_shift_limit=30, 
                val_shift_limit=20, 
                p=1.0
            ),
            A.RGBShift(r_shift_limit=20, g_shift_limit=20, b_shift_limit=20, p=1.0),
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=1.0),
        ], p=0.8),
        
        # Quality augmentations
        A.OneOf([
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MedianBlur(blur_limit=5, p=1.0),
            A.MotionBlur(blur_limit=5, p=1.0),
        ], p=0.3),
        
        A.OneOf([
            A.GaussNoise(var_limit=(10.0, 50.0), p=1.0),
            A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1.0),
        ], p=0.3),
        
        A.ImageCompression(quality_lower=75, quality_upper=100, p=0.3),
        
        # Regularization: Random erasing
        A.CoarseDropout(
            max_holes=8, 
            max_height=img_size//8, 
            max_width=img_size//8, 
            min_holes=3,
            fill_value=0,
            p=0.5
        ),
        
        # Normalization (ImageNet statistics)
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


def get_val_transforms(img_size: int = 224) -> A.Compose:
    """
    Validation/Test Augmentation Pipeline (Minimal, for fair evaluation)
    
    Args:
        img_size: Target image size
    
    Returns:
        Albumentations Compose object
    """
    return A.Compose([
        A.Resize(img_size, img_size),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


def create_dataloaders(
    root_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    img_size: int = 224,
    num_classes: int = 10
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders
    
    Args:
        root_dir: Root directory path (e.g., 'D:/Thesis-I/Dataset')
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading
        img_size: Input image size
        num_classes: Number of classes to use
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    
    # Create datasets
    train_dataset = IP102Dataset(
        root_dir=root_dir,
        split='train',
        num_classes=num_classes,
        transform=get_train_transforms(img_size)
    )
    
    val_dataset = IP102Dataset(
        root_dir=root_dir,
        split='val',
        num_classes=num_classes,
        transform=get_val_transforms(img_size)
    )
    
    test_dataset = IP102Dataset(
        root_dir=root_dir,
        split='test',
        num_classes=num_classes,
        transform=get_val_transforms(img_size)
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the dataset
    root_dir = r"D:\Thesis-I\Dataset"
    
    train_loader, val_loader, test_loader = create_dataloaders(
        root_dir=root_dir,
        batch_size=8,
        num_workers=0,
        img_size=224,
        num_classes=10
    )
    
    print(f"\nDataLoader Statistics:")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Test loading a batch
    images, labels = next(iter(train_loader))
    print(f"\nSample batch:")
    print(f"Images shape: {images.shape}")
    print(f"Labels shape: {labels.shape}")
    print(f"Image range: [{images.min():.3f}, {images.max():.3f}]")
