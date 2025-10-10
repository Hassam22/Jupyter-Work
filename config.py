"""
Configuration file for IP102 Hybrid Pooled MultiHead Attention Model
"""

import torch
from torchvision import transforms

class Config:
    # Dataset Configuration
    DATASET_PATH = "IP102"
    NUM_CLASSES = 3
    IMAGE_SIZE = 384
    BATCH_SIZE = 32
    NUM_WORKERS = 4
    
    # Model Configuration
    MODEL_NAME = "HybridPooledMultiHeadAttention"
    EMBED_DIM = 512
    NUM_HEADS = 8
    NUM_LAYERS = 4
    DROPOUT = 0.1
    
    # Attention Configuration
    POOL_TYPES = ['max', 'avg', 'spectral']
    ATTENTION_FUSION = 'adaptive'
    SCALES = [32, 64, 128, 256]
    
    # Training Configuration
    EPOCHS = 200
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    WARMUP_EPOCHS = 10
    PATIENCE = 20
    
    # Loss Configuration
    FOCAL_ALPHA = 0.25
    FOCAL_GAMMA = 2.0
    LABEL_SMOOTHING = 0.1
    
    # Augmentation Configuration
    MIXUP_ALPHA = 0.2
    CUTMIX_ALPHA = 1.0
    GRIDMASK_PROB = 0.5
    
    # Background Suppression
    SALIENCY_THRESHOLD = 0.7
    SUPPRESSION_FACTOR = 0.3
    
    # Occlusion Robustness
    OCCLUSION_RATIO = 0.2
    COMPLETION_STRATEGY = 'attention'
    
    # Device Configuration
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Paths
    CHECKPOINT_DIR = "checkpoints"
    LOG_DIR = "logs"
    RESULTS_DIR = "results"
    
    # ImageNet normalization
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]
    
    def __init__(self):
        # Create directories
        import os
        os.makedirs(self.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(self.LOG_DIR, exist_ok=True)
        os.makedirs(self.RESULTS_DIR, exist_ok=True)