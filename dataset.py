"""
IP102 Dataset Loader with Advanced Augmentation and Preprocessing
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
import random
from collections import Counter

class IP102Dataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None, config=None):
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        self.config = config
        self.samples = []
        self.class_weights = None
        
        # Load samples
        self._load_samples()
        
        # Calculate class weights for handling imbalance
        if split == 'train':
            self._calculate_class_weights()
    
    def _load_samples(self):
        """Load all samples from the dataset"""
        split_dir = os.path.join(self.root_dir, 'classification', self.split)
        
        for class_id in range(self.config.NUM_CLASSES):
            class_dir = os.path.join(split_dir, str(class_id))
            if not os.path.exists(class_dir):
                continue
                
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(class_dir, filename)
                    self.samples.append((img_path, class_id))
    
    def _calculate_class_weights(self):
        """Calculate class weights for handling class imbalance"""
        class_counts = Counter([sample[1] for sample in self.samples])
        total_samples = len(self.samples)
        
        # Calculate inverse frequency weights
        self.class_weights = []
        for class_id in range(self.config.NUM_CLASSES):
            if class_id in class_counts:
                weight = total_samples / (self.config.NUM_CLASSES * class_counts[class_id])
                self.class_weights.append(weight)
            else:
                self.class_weights.append(1.0)
        
        self.class_weights = torch.FloatTensor(self.class_weights)
        print(f"Class weights: {self.class_weights}")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        image = np.array(image)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        else:
            # Convert to tensor if no transform
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        return image, label

def get_transforms(config, split='train'):
    """Get augmentation transforms for different splits"""
    
    if split == 'train':
        return A.Compose([
            A.Resize(config.IMAGE_SIZE, config.IMAGE_SIZE),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.3),
            A.RandomRotate90(p=0.3),
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.5
            ),
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=0.5
            ),
            A.GaussNoise(var_limit=(10.0, 50.0), p=0.3),
            A.GaussianBlur(blur_limit=3, p=0.3),
            A.MotionBlur(blur_limit=3, p=0.3),
            A.GridDistortion(
                num_steps=5,
                distort_limit=0.3,
                p=0.3
            ),
            A.ElasticTransform(
                alpha=1,
                sigma=50,
                alpha_affine=50,
                p=0.3
            ),
            A.CoarseDropout(
                max_holes=8,
                max_height=32,
                max_width=32,
                min_holes=1,
                min_height=8,
                min_width=8,
                fill_value=0,
                p=0.3
            ),
            A.Normalize(
                mean=config.IMAGENET_MEAN,
                std=config.IMAGENET_STD
            ),
            ToTensorV2()
        ])
    
    elif split == 'val':
        return A.Compose([
            A.Resize(config.IMAGE_SIZE, config.IMAGE_SIZE),
            A.Normalize(
                mean=config.IMAGENET_MEAN,
                std=config.IMAGENET_STD
            ),
            ToTensorV2()
        ])
    
    else:  # test
        return A.Compose([
            A.Resize(config.IMAGE_SIZE, config.IMAGE_SIZE),
            A.Normalize(
                mean=config.IMAGENET_MEAN,
                std=config.IMAGENET_STD
            ),
            ToTensorV2()
        ])

def get_dataloaders(config):
    """Create data loaders for train, validation, and test sets"""
    
    # Get transforms
    train_transform = get_transforms(config, 'train')
    val_transform = get_transforms(config, 'val')
    test_transform = get_transforms(config, 'test')
    
    # Create datasets
    train_dataset = IP102Dataset(
        config.DATASET_PATH, 
        'train', 
        train_transform, 
        config
    )
    
    val_dataset = IP102Dataset(
        config.DATASET_PATH, 
        'val', 
        val_transform, 
        config
    )
    
    test_dataset = IP102Dataset(
        config.DATASET_PATH, 
        'test', 
        test_transform, 
        config
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, train_dataset.class_weights

class MixUp:
    """MixUp augmentation"""
    def __init__(self, alpha=0.2):
        self.alpha = alpha
    
    def __call__(self, batch):
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        batch_size = batch[0].size(0)
        index = torch.randperm(batch_size).to(batch[0].device)
        
        mixed_x = lam * batch[0] + (1 - lam) * batch[0][index, :]
        y_a, y_b = batch[1], batch[1][index]
        
        return mixed_x, y_a, y_b, lam

class CutMix:
    """CutMix augmentation"""
    def __init__(self, alpha=1.0):
        self.alpha = alpha
    
    def __call__(self, batch):
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1
        
        batch_size = batch[0].size(0)
        index = torch.randperm(batch_size).to(batch[0].device)
        
        y_a, y_b = batch[1], batch[1][index]
        bbx1, bby1, bbx2, bby2 = self.rand_bbox(batch[0].size(), lam)
        batch[0][:, :, bbx1:bbx2, bby1:bby2] = batch[0][index, :, bbx1:bbx2, bby1:bby2]
        
        # Adjust lambda to exactly match pixel ratio
        lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (batch[0].size()[-1] * batch[0].size()[-2]))
        
        return batch[0], y_a, y_b, lam
    
    def rand_bbox(self, size, lam):
        W = size[2]
        H = size[3]
        cut_rat = np.sqrt(1. - lam)
        cut_w = int(W * cut_rat)
        cut_h = int(H * cut_rat)
        
        # uniform
        cx = np.random.randint(W)
        cy = np.random.randint(H)
        
        bbx1 = np.clip(cx - cut_w // 2, 0, W)
        bby1 = np.clip(cy - cut_h // 2, 0, H)
        bbx2 = np.clip(cx + cut_w // 2, 0, W)
        bby2 = np.clip(cy + cut_h // 2, 0, H)
        
        return bbx1, bby1, bbx2, bby2