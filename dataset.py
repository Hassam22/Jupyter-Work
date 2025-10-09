"""
IP102 Dataset Implementation for Pest Classification
Supports the first 10 classes with advanced augmentations and efficient data loading.
"""

import os
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Tuple, List, Dict, Optional
import random
from pathlib import Path

class IP102Dataset(Dataset):
    """
    Custom Dataset class for IP102 pest classification dataset.
    Supports advanced augmentations using Albumentations library.
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        num_classes: int = 10,
        transform: Optional[A.Compose] = None,
        image_size: int = 224
    ):
        """
        Initialize IP102 Dataset
        
        Args:
            data_dir: Path to dataset directory (D:/Thesis-I/Dataset)
            split: 'train', 'val', or 'test'
            num_classes: Number of classes to use (default: 10)
            transform: Albumentations transform pipeline
            image_size: Target image size for resizing
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.num_classes = num_classes
        self.image_size = image_size
        self.transform = transform
        
        # Load class names
        self.class_names = self._load_class_names()
        
        # Load image paths and labels
        self.samples = self._load_samples()
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
        print(f"Using first {num_classes} classes: {self.class_names[:num_classes]}")
    
    def _load_class_names(self) -> List[str]:
        """Load class names from classes.txt"""
        classes_file = self.data_dir / 'classes.txt'
        if classes_file.exists():
            with open(classes_file, 'r') as f:
                classes = [line.strip() for line in f.readlines()]
            return classes[:self.num_classes]
        else:
            # Fallback to directory names
            class_dirs = sorted([d.name for d in (self.data_dir / 'classification' / 'train').iterdir() 
                               if d.is_dir() and d.name.isdigit()])
            return class_dirs[:self.num_classes]
    
    def _load_samples(self) -> List[Tuple[str, int]]:
        """Load image paths and labels"""
        samples = []
        
        # Try to load from text files first
        split_file = self.data_dir / f'{self.split}.txt'
        if split_file.exists():
            samples = self._load_from_text_file(split_file)
        else:
            # Fallback to directory structure
            samples = self._load_from_directories()
        
        # Filter to only include first num_classes
        filtered_samples = [(path, label) for path, label in samples if label < self.num_classes]
        return filtered_samples
    
    def _load_from_text_file(self, split_file: Path) -> List[Tuple[str, int]]:
        """Load samples from split text file"""
        samples = []
        with open(split_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 2:
                    img_path = parts[0]
                    label = int(parts[1]) - 1  # Convert to 0-based indexing
                    full_path = self.data_dir / img_path
                    if full_path.exists():
                        samples.append((str(full_path), label))
        return samples
    
    def _load_from_directories(self) -> List[Tuple[str, int]]:
        """Load samples from directory structure"""
        samples = []
        split_dir = self.data_dir / 'classification' / self.split
        
        if not split_dir.exists():
            raise ValueError(f"Split directory not found: {split_dir}")
        
        for class_idx in range(1, self.num_classes + 1):
            class_dir = split_dir / str(class_idx)
            if class_dir.exists():
                for img_file in class_dir.glob('*.jpg'):
                    samples.append((str(img_file), class_idx - 1))  # 0-based indexing
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get a single sample"""
        img_path, label = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
            image = np.array(image)
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            # Return a black image as fallback
            image = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        else:
            # Default transform
            transform = A.Compose([
                A.Resize(self.image_size, self.image_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
            transformed = transform(image=image)
            image = transformed['image']
        
        return image, label
    
    def get_class_distribution(self) -> Dict[int, int]:
        """Get class distribution for the current split"""
        distribution = {}
        for _, label in self.samples:
            distribution[label] = distribution.get(label, 0) + 1
        return distribution

def get_transforms(image_size: int = 224, split: str = 'train') -> A.Compose:
    """
    Get advanced augmentation transforms for different splits
    
    Args:
        image_size: Target image size
        split: 'train', 'val', or 'test'
    
    Returns:
        Albumentations transform pipeline
    """
    
    if split == 'train':
        # Advanced training augmentations for high accuracy
        return A.Compose([
            # Geometric transforms
            A.Resize(image_size + 32, image_size + 32),
            A.RandomCrop(image_size, image_size),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.2),
            A.RandomRotate90(p=0.5),
            A.Rotate(limit=15, p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=15,
                p=0.5
            ),
            
            # Color and lighting augmentations
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=10,
                p=0.5
            ),
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1,
                p=0.5
            ),
            
            # Noise and blur
            A.OneOf([
                A.GaussNoise(var_limit=(10.0, 50.0)),
                A.GaussianBlur(blur_limit=(1, 3)),
                A.MotionBlur(blur_limit=3),
            ], p=0.3),
            
            # Advanced augmentations
            A.GridDistortion(p=0.2),
            A.ElasticTransform(p=0.2),
            A.Cutout(
                num_holes=8,
                max_h_size=16,
                max_w_size=16,
                fill_value=0,
                p=0.3
            ),
            
            # Normalization and tensor conversion
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    else:
        # Validation and test transforms (no augmentation)
        return A.Compose([
            A.Resize(image_size, image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])

def create_data_loaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    image_size: int = 224,
    num_classes: int = 10
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create data loaders for train, validation, and test splits
    
    Args:
        data_dir: Path to dataset directory
        batch_size: Batch size for training
        num_workers: Number of worker processes
        image_size: Target image size
        num_classes: Number of classes to use
    
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    
    # Create transforms
    train_transform = get_transforms(image_size, 'train')
    val_transform = get_transforms(image_size, 'val')
    test_transform = get_transforms(image_size, 'test')
    
    # Create datasets
    train_dataset = IP102Dataset(
        data_dir=data_dir,
        split='train',
        num_classes=num_classes,
        transform=train_transform,
        image_size=image_size
    )
    
    val_dataset = IP102Dataset(
        data_dir=data_dir,
        split='val',
        num_classes=num_classes,
        transform=val_transform,
        image_size=image_size
    )
    
    test_dataset = IP102Dataset(
        data_dir=data_dir,
        split='test',
        num_classes=num_classes,
        transform=test_transform,
        image_size=image_size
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
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Print dataset statistics
    print(f"\nDataset Statistics:")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    print(f"\nClass distribution (Train):")
    train_dist = train_dataset.get_class_distribution()
    for class_idx, count in sorted(train_dist.items()):
        class_name = train_dataset.class_names[class_idx] if class_idx < len(train_dataset.class_names) else f"Class_{class_idx}"
        print(f"  {class_name}: {count} samples")
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Test dataset loading
    data_dir = "D:/Thesis-I/Dataset"  # Update this path as needed
    
    try:
        train_loader, val_loader, test_loader = create_data_loaders(
            data_dir=data_dir,
            batch_size=16,
            num_workers=2,
            image_size=224,
            num_classes=10
        )
        
        print("\n✓ Dataset loading successful!")
        
        # Test a batch
        for batch_idx, (images, labels) in enumerate(train_loader):
            print(f"Batch {batch_idx}: Images shape: {images.shape}, Labels: {labels}")
            if batch_idx >= 2:  # Only test first few batches
                break
                
    except Exception as e:
        print(f"✗ Dataset loading failed: {e}")
        print("Please check the dataset path and structure.")