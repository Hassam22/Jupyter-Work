"""
IP102 Dataset Loader with Advanced Augmentations
Optimized for 3-class insect pest classification
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
import numpy as np
from PIL import Image
import os
from typing import Tuple, Optional, List, Dict
import random
import cv2


class GridMask(object):
    """
    GridMask augmentation for improved robustness
    """
    def __init__(self, d1=96, d2=224, rotate=360, ratio=0.6, mode=1, prob=0.8):
        self.d1 = d1
        self.d2 = d2
        self.rotate = rotate
        self.ratio = ratio
        self.mode = mode
        self.prob = prob
    
    def __call__(self, img):
        if random.random() > self.prob:
            return img
        
        img = np.array(img)
        h, w = img.shape[:2]
        
        # Random grid size
        d = random.randint(self.d1, self.d2)
        
        # Create mask
        mask = np.ones((h, w), np.float32)
        
        l = int(d * self.ratio + 0.5)
        st_h = random.randint(0, d)
        st_w = random.randint(0, d)
        
        for i in range(-1, h // d + 1):
            s = d * i + st_h
            t = s + l
            s = max(min(s, h), 0)
            t = max(min(t, h), 0)
            mask[s:t, :] = 0
        
        for i in range(-1, w // d + 1):
            s = d * i + st_w
            t = s + l
            s = max(min(s, w), 0)
            t = max(min(t, w), 0)
            mask[:, s:t] = 0
        
        if self.mode == 1:
            mask = 1 - mask
        
        mask = np.expand_dims(mask, axis=2)
        img = img * mask
        
        return Image.fromarray(img.astype(np.uint8))


class MixUp:
    """
    MixUp augmentation
    """
    def __init__(self, alpha: float = 0.2):
        self.alpha = alpha
    
    def __call__(self, batch_images: torch.Tensor, batch_labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        batch_size = batch_images.size(0)
        index = torch.randperm(batch_size).to(batch_images.device)
        
        mixed_images = lam * batch_images + (1 - lam) * batch_images[index]
        labels_a, labels_b = batch_labels, batch_labels[index]
        
        return mixed_images, labels_a, labels_b, lam


class CutMix:
    """
    CutMix augmentation
    """
    def __init__(self, alpha: float = 1.0, prob: float = 0.5):
        self.alpha = alpha
        self.prob = prob
    
    def __call__(self, batch_images: torch.Tensor, batch_labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
        if random.random() > self.prob:
            return batch_images, batch_labels, batch_labels, 1.0
        
        batch_size = batch_images.size(0)
        index = torch.randperm(batch_size).to(batch_images.device)
        
        lam = np.random.beta(self.alpha, self.alpha)
        
        _, _, H, W = batch_images.shape
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        # Uniform sampling
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        batch_images[:, :, bby1:bby2, bbx1:bbx2] = batch_images[index, :, bby1:bby2, bbx1:bbx2]
        
        # Adjust lambda
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (W * H))
        
        labels_a, labels_b = batch_labels, batch_labels[index]
        
        return batch_images, labels_a, labels_b, lam


class IP102Dataset(Dataset):
    """
    IP102 Dataset for insect pest classification
    Supports 3-class subset with advanced augmentations
    """
    def __init__(self,
                 root_dir: str,
                 split: str = 'train',
                 img_size: int = 384,
                 num_classes: int = 3,
                 use_augmentation: bool = True,
                 autoaugment: bool = True):
        """
        Args:
            root_dir: Root directory of IP102 dataset
            split: 'train', 'val', or 'test'
            img_size: Target image size
            num_classes: Number of classes to use (3 for this task)
            use_augmentation: Whether to apply augmentations
            autoaugment: Whether to use AutoAugment
        """
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size
        self.num_classes = num_classes
        self.use_augmentation = use_augmentation and (split == 'train')
        
        # Data directory
        self.data_dir = os.path.join(root_dir, 'classification', split)
        
        # Load samples
        self.samples = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        
        # Only use first num_classes classes
        available_classes = sorted([d for d in os.listdir(self.data_dir) 
                                   if os.path.isdir(os.path.join(self.data_dir, d))])[:num_classes]
        
        for idx, class_name in enumerate(available_classes):
            self.class_to_idx[class_name] = idx
            self.idx_to_class[idx] = class_name
            
            class_dir = os.path.join(self.data_dir, class_name)
            images = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
            
            for img_name in images:
                img_path = os.path.join(class_dir, img_name)
                self.samples.append((img_path, idx))
        
        print(f"{split} set: {len(self.samples)} images from {len(available_classes)} classes")
        
        # Calculate class weights for handling imbalance
        self.class_weights = self._calculate_class_weights()
        
        # Define transforms
        self._setup_transforms(autoaugment)
    
    def _calculate_class_weights(self) -> torch.Tensor:
        """Calculate class weights for handling imbalance"""
        class_counts = np.zeros(self.num_classes)
        for _, label in self.samples:
            class_counts[label] += 1
        
        # Inverse frequency weighting
        total = len(self.samples)
        weights = total / (self.num_classes * class_counts)
        
        return torch.FloatTensor(weights)
    
    def _setup_transforms(self, autoaugment: bool):
        """Setup data augmentation transforms"""
        
        if self.use_augmentation:
            # Training augmentations
            transform_list = [
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.3),
                transforms.RandomRotation(degrees=30),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.8, 1.2)),
            ]
            
            # Add AutoAugment if enabled
            if autoaugment:
                transform_list.append(transforms.AutoAugment(transforms.AutoAugmentPolicy.IMAGENET))
            
            # Add GridMask
            transform_list.append(GridMask(d1=96, d2=224, prob=0.5))
            
            # Random erasing for occlusion robustness
            transform_list.extend([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.5, scale=(0.02, 0.2), ratio=(0.3, 3.3))
            ])
            
            self.transform = transforms.Compose(transform_list)
        else:
            # Validation/Test transforms
            self.transform = transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a blank image in case of error
            image = Image.new('RGB', (self.img_size, self.img_size), (0, 0, 0))
        
        # Apply transforms
        image = self.transform(image)
        
        return image, label
    
    def get_class_weights(self) -> torch.Tensor:
        """Return class weights for loss function"""
        return self.class_weights
    
    def get_weighted_sampler(self) -> WeightedRandomSampler:
        """Get weighted sampler for handling class imbalance"""
        sample_weights = [self.class_weights[label] for _, label in self.samples]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        return sampler


class TestTimeAugmentation:
    """
    Test Time Augmentation for improved inference
    """
    def __init__(self, 
                 img_size: int = 384,
                 scales: List[float] = [0.8, 1.0, 1.2],
                 use_flips: bool = True):
        self.img_size = img_size
        self.scales = scales
        self.use_flips = use_flips
        
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )
    
    def __call__(self, image: Image.Image) -> List[torch.Tensor]:
        """Generate multiple augmented versions of the image"""
        augmented = []
        
        for scale in self.scales:
            # Resize with scale
            size = int(self.img_size * scale)
            
            # Original orientation
            img = transforms.Resize((size, size))(image)
            img = transforms.CenterCrop(self.img_size)(img)
            img_tensor = transforms.ToTensor()(img)
            img_tensor = self.normalize(img_tensor)
            augmented.append(img_tensor)
            
            # Horizontal flip
            if self.use_flips:
                img_flip = transforms.functional.hflip(img)
                img_flip_tensor = transforms.ToTensor()(img_flip)
                img_flip_tensor = self.normalize(img_flip_tensor)
                augmented.append(img_flip_tensor)
        
        return augmented


def create_dataloaders(data_root: str,
                      batch_size: int = 32,
                      num_classes: int = 3,
                      img_size: int = 384,
                      num_workers: int = 4,
                      use_weighted_sampler: bool = True) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test dataloaders
    """
    
    # Create datasets
    train_dataset = IP102Dataset(
        root_dir=data_root,
        split='train',
        img_size=img_size,
        num_classes=num_classes,
        use_augmentation=True,
        autoaugment=True
    )
    
    val_dataset = IP102Dataset(
        root_dir=data_root,
        split='val',
        img_size=img_size,
        num_classes=num_classes,
        use_augmentation=False,
        autoaugment=False
    )
    
    test_dataset = IP102Dataset(
        root_dir=data_root,
        split='test',
        img_size=img_size,
        num_classes=num_classes,
        use_augmentation=False,
        autoaugment=False
    )
    
    # Create samplers
    if use_weighted_sampler:
        train_sampler = train_dataset.get_weighted_sampler()
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=train_sampler,
            num_workers=num_workers,
            pin_memory=True
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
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
    
    return train_loader, val_loader, test_loader, train_dataset.get_class_weights()


if __name__ == "__main__":
    # Test dataset loading
    print("Testing IP102 Dataset Loader...")
    
    # This will fail without actual data, but shows the interface
    try:
        train_loader, val_loader, test_loader, class_weights = create_dataloaders(
            data_root='./IP102',
            batch_size=4,
            num_classes=3,
            img_size=384
        )
        
        print(f"Train batches: {len(train_loader)}")
        print(f"Val batches: {len(val_loader)}")
        print(f"Test batches: {len(test_loader)}")
        print(f"Class weights: {class_weights}")
        
        # Test one batch
        images, labels = next(iter(train_loader))
        print(f"Batch images shape: {images.shape}")
        print(f"Batch labels shape: {labels.shape}")
        
    except Exception as e:
        print(f"Expected error (no data present): {e}")
