"""
Configuration file for Pest Classification System
Centralized configuration management for all components.
"""

import os
from pathlib import Path
from typing import Dict, Any, List

class Config:
    """Main configuration class for the pest classification system"""
    
    # Dataset Configuration
    DATASET_PATH = "D:/Thesis-I/Dataset"
    NUM_CLASSES = 10
    IMAGE_SIZE = 224
    
    # Training Configuration
    BATCH_SIZE = {
        'efficientnetv2': 32,
        'convnext': 24,
        'swin': 20
    }
    
    LEARNING_RATE = {
        'efficientnetv2': 2e-4,
        'convnext': 1e-4,
        'swin': 1e-4
    }
    
    # Model Configuration
    MODEL_VARIANTS = {
        'efficientnetv2': 's',
        'convnext': 'tiny',
        'swin': 'tiny_patch4_window7_224'
    }
    
    # Training Hyperparameters
    EPOCHS = 100
    PATIENCE = 20
    MIN_DELTA = 0.001
    WEIGHT_DECAY = 1e-4
    
    # Optimization Settings
    OPTIMIZER = 'adamw'
    SCHEDULER = 'cosine'
    USE_AMP = True  # Mixed precision training
    
    # Data Loading
    NUM_WORKERS = 4
    PIN_MEMORY = True
    DROP_LAST = True
    
    # Output Paths
    OUTPUT_DIR = "D:/Thesis-I/Dataset/models"
    EVALUATION_DIR = "evaluation_results"
    
    # Hardware Configuration
    DEVICE = 'cuda'  # 'cuda' or 'cpu'
    
    # Augmentation Configuration
    AUGMENTATION_CONFIG = {
        'train': {
            'resize_padding': 32,
            'horizontal_flip_prob': 0.5,
            'vertical_flip_prob': 0.2,
            'rotate90_prob': 0.5,
            'rotate_limit': 15,
            'rotate_prob': 0.5,
            'shift_scale_rotate_prob': 0.5,
            'brightness_contrast_prob': 0.5,
            'hue_saturation_value_prob': 0.5,
            'color_jitter_prob': 0.5,
            'noise_blur_prob': 0.3,
            'grid_distortion_prob': 0.2,
            'elastic_transform_prob': 0.2,
            'cutout_prob': 0.3,
            'cutout_holes': 8,
            'cutout_size': 16
        }
    }
    
    # Class Names (first 10 classes of IP102)
    CLASS_NAMES = [
        "Class_1", "Class_2", "Class_3", "Class_4", "Class_5",
        "Class_6", "Class_7", "Class_8", "Class_9", "Class_10"
    ]
    
    @classmethod
    def get_model_config(cls, model_type: str) -> Dict[str, Any]:
        """Get configuration for specific model type"""
        return {
            'model_type': model_type,
            'num_classes': cls.NUM_CLASSES,
            'variant': cls.MODEL_VARIANTS.get(model_type, 's'),
            'batch_size': cls.BATCH_SIZE.get(model_type, 32),
            'learning_rate': cls.LEARNING_RATE.get(model_type, 2e-4),
            'image_size': cls.IMAGE_SIZE,
            'epochs': cls.EPOCHS,
            'patience': cls.PATIENCE,
            'min_delta': cls.MIN_DELTA,
            'weight_decay': cls.WEIGHT_DECAY,
            'optimizer': cls.OPTIMIZER,
            'scheduler': cls.SCHEDULER,
            'use_amp': cls.USE_AMP,
            'output_dir': cls.OUTPUT_DIR
        }
    
    @classmethod
    def get_data_config(cls) -> Dict[str, Any]:
        """Get data loading configuration"""
        return {
            'data_dir': cls.DATASET_PATH,
            'num_classes': cls.NUM_CLASSES,
            'image_size': cls.IMAGE_SIZE,
            'num_workers': cls.NUM_WORKERS,
            'pin_memory': cls.PIN_MEMORY,
            'drop_last': cls.DROP_LAST
        }
    
    @classmethod
    def update_paths(cls, dataset_path: str = None, output_dir: str = None):
        """Update paths for different environments"""
        if dataset_path:
            cls.DATASET_PATH = dataset_path
        if output_dir:
            cls.OUTPUT_DIR = output_dir
    
    @classmethod
    def validate_config(cls) -> List[str]:
        """Validate configuration and return any issues"""
        issues = []
        
        # Check dataset path
        if not Path(cls.DATASET_PATH).exists():
            issues.append(f"Dataset path does not exist: {cls.DATASET_PATH}")
        
        # Check output directory parent
        output_parent = Path(cls.OUTPUT_DIR).parent
        if not output_parent.exists():
            issues.append(f"Output directory parent does not exist: {output_parent}")
        
        # Validate model configurations
        for model_type in cls.BATCH_SIZE.keys():
            if model_type not in cls.LEARNING_RATE:
                issues.append(f"Missing learning rate for model: {model_type}")
            if model_type not in cls.MODEL_VARIANTS:
                issues.append(f"Missing variant for model: {model_type}")
        
        return issues

# RTX 3050 Optimized Configurations
RTX_3050_CONFIG = {
    'memory_limit_gb': 8,
    'recommended_batch_sizes': {
        'efficientnetv2': 32,
        'convnext': 24,
        'swin': 20
    },
    'max_batch_sizes': {
        'efficientnetv2': 48,
        'convnext': 36,
        'swin': 28
    },
    'gradient_accumulation_steps': {
        'efficientnetv2': 1,
        'convnext': 1,
        'swin': 2
    }
}

# Performance Benchmarks
PERFORMANCE_TARGETS = {
    'accuracy': 0.99,
    'precision': 0.98,
    'recall': 0.98,
    'f1_score': 0.98,
    'training_time_hours': {
        'efficientnetv2': 4,
        'convnext': 5,
        'swin': 6
    }
}

# Logging Configuration
LOGGING_CONFIG = {
    'log_level': 'INFO',
    'log_format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'save_logs': True,
    'tensorboard': True,
    'wandb': False  # Set to True if using Weights & Biases
}

def get_optimal_config_for_gpu(gpu_memory_gb: float) -> Dict[str, Any]:
    """Get optimal configuration based on GPU memory"""
    if gpu_memory_gb >= 8:
        # RTX 3050 or better
        return {
            'batch_size_multiplier': 1.0,
            'use_amp': True,
            'gradient_accumulation': 1,
            'num_workers': 4
        }
    elif gpu_memory_gb >= 6:
        # RTX 3060 or similar
        return {
            'batch_size_multiplier': 0.8,
            'use_amp': True,
            'gradient_accumulation': 1,
            'num_workers': 4
        }
    elif gpu_memory_gb >= 4:
        # GTX 1660 or similar
        return {
            'batch_size_multiplier': 0.6,
            'use_amp': True,
            'gradient_accumulation': 2,
            'num_workers': 2
        }
    else:
        # Lower-end GPUs
        return {
            'batch_size_multiplier': 0.4,
            'use_amp': True,
            'gradient_accumulation': 4,
            'num_workers': 1
        }

def print_config_summary():
    """Print configuration summary"""
    print("=" * 60)
    print("PEST CLASSIFICATION SYSTEM - CONFIGURATION SUMMARY")
    print("=" * 60)
    
    print(f"Dataset Path: {Config.DATASET_PATH}")
    print(f"Output Directory: {Config.OUTPUT_DIR}")
    print(f"Number of Classes: {Config.NUM_CLASSES}")
    print(f"Image Size: {Config.IMAGE_SIZE}")
    print(f"Training Epochs: {Config.EPOCHS}")
    print(f"Mixed Precision: {Config.USE_AMP}")
    
    print(f"\nModel Configurations:")
    for model_type in Config.BATCH_SIZE.keys():
        config = Config.get_model_config(model_type)
        print(f"  {model_type.upper()}:")
        print(f"    Batch Size: {config['batch_size']}")
        print(f"    Learning Rate: {config['learning_rate']}")
        print(f"    Variant: {config['variant']}")
    
    print(f"\nPerformance Targets:")
    for metric, target in PERFORMANCE_TARGETS.items():
        if metric != 'training_time_hours':
            print(f"  {metric.replace('_', ' ').title()}: {target}")
    
    print("=" * 60)

if __name__ == "__main__":
    # Validate configuration
    issues = Config.validate_config()
    
    if issues:
        print("Configuration Issues Found:")
        for issue in issues:
            print(f"  ❌ {issue}")
    else:
        print("✅ Configuration validation passed!")
    
    # Print configuration summary
    print_config_summary()