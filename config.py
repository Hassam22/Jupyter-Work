"""
Configuration for Hybrid Pooled MultiHead Attention Model - IP102 Dataset
State-of-the-art architecture for >98% test accuracy
"""

import torch

class Config:
    # Dataset Configuration
    DATA_ROOT = './IP102'
    NUM_CLASSES = 3  # Using only 3 classes as specified
    IMG_SIZE = 384  # High resolution for IP102
    
    # Model Architecture
    MODEL_NAME = 'HybridPooledMultiHeadAttention'
    BACKBONE = 'efficientnet_b3'  # Strong feature extractor
    ATTENTION_HEADS = 8
    EMBED_DIM = 512
    POOL_TYPES = ['max', 'avg', 'spectral']
    MULTI_SCALE_SIZES = [32, 64, 128, 256]
    
    # Hybrid Attention Parameters
    CHANNEL_ATTENTION = True
    SPATIAL_ATTENTION = True
    MULTISCALE_ATTENTION = True
    ATTENTION_FUSION = 'adaptive'
    
    # Background Suppression
    SALIENCY_THRESHOLD = 0.7
    SUPPRESSION_FACTOR = 0.3
    
    # Occlusion Robustness
    OCCLUSION_RATIO = 0.2
    COMPLETION_STRATEGY = 'attention'
    
    # Training Configuration
    BATCH_SIZE = 32
    EPOCHS = 200
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 0.05
    WARMUP_EPOCHS = 10
    
    # Optimizer and Scheduler
    OPTIMIZER = 'AdamW'  # Using AdamW (Lion not in standard PyTorch)
    SCHEDULER = 'CosineAnnealingWarmRestarts'
    T_0 = 10
    T_MULT = 2
    
    # Loss Function
    FOCAL_LOSS_ALPHA = 0.25
    FOCAL_LOSS_GAMMA = 2.0
    LABEL_SMOOTHING = 0.1
    
    # Regularization
    STOCHASTIC_DEPTH_RATE = 0.2
    DROPOUT_RATE = 0.3
    
    # Data Augmentation
    MIXUP_ALPHA = 0.2
    CUTMIX_ALPHA = 1.0
    CUTMIX_PROB = 0.5
    AUTOAUGMENT = True
    
    # Training Strategy
    EARLY_STOPPING = True
    PATIENCE = 20
    USE_MODEL_EMA = True
    EMA_DECAY = 0.9999
    
    # Test Time Augmentation
    TTA_ENABLE = True
    TTA_SCALES = [0.8, 1.0, 1.2]
    TTA_FLIPS = True
    
    # Hardware
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    NUM_WORKERS = 4
    PIN_MEMORY = True
    
    # Checkpointing
    SAVE_DIR = './checkpoints'
    LOG_DIR = './logs'
    SAVE_BEST_ONLY = True
    
    # Visualization
    VIS_DIR = './visualizations'
    SAVE_ATTENTION_MAPS = True
    
    # Curriculum Learning
    CURRICULUM_LEARNING = True
    CURRICULUM_STAGES = 3
