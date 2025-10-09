#!/usr/bin/env python3
"""
Configuration file for Pest Image Classification
Centralized configuration management for easy parameter tuning
"""

from dataclasses import dataclass
from typing import Dict, List, Any

@dataclass
class DataConfig:
    """Data loading and preprocessing configuration"""
    data_dir: str = r"D:\Thesis-I\Dataset"
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    first_n_classes: int = 10
    train_augment: bool = True
    pin_memory: bool = True

@dataclass
class ModelConfig:
    """Model architecture configuration"""
    model_name: str = "efficientnetv2_s"
    num_classes: int = 10
    pretrained: bool = True
    dropout_rate: float = 0.2
    custom_head: bool = True

@dataclass
class TrainingConfig:
    """Training hyperparameters"""
    epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 0.01
    optimizer: str = "adamw"  # adamw, sgd, adam
    loss_type: str = "label_smoothing"  # cross_entropy, label_smoothing, focal
    label_smoothing: float = 0.1
    focal_alpha: float = 1.0
    focal_gamma: float = 2.0
    
    # Learning rate scheduling
    warmup_epochs: int = 5
    min_lr: float = 1e-6
    
    # Mixed precision training
    use_amp: bool = True
    
    # Early stopping
    patience: int = 15
    min_delta: float = 0.001

@dataclass
class AugmentationConfig:
    """Data augmentation configuration"""
    # Geometric augmentations
    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.3
    rotation_limit: int = 45
    rotation_prob: float = 0.7
    
    # Color augmentations
    brightness_limit: float = 0.3
    contrast_limit: float = 0.3
    hue_shift_limit: int = 20
    sat_shift_limit: int = 30
    val_shift_limit: int = 20
    color_prob: float = 0.9
    
    # Noise augmentations
    gauss_noise_var: tuple = (10.0, 50.0)
    gauss_noise_prob: float = 0.5
    gaussian_blur_prob: float = 0.3
    motion_blur_prob: float = 0.3
    noise_prob: float = 0.6
    
    # Advanced augmentations
    elastic_alpha: int = 1
    elastic_sigma: int = 50
    elastic_prob: float = 0.5
    grid_distort_prob: float = 0.5
    optical_distort_prob: float = 0.5
    advanced_prob: float = 0.4
    
    # Cutout augmentations
    coarse_dropout_prob: float = 0.5
    cutout_prob: float = 0.5
    cutout_prob_total: float = 0.3

@dataclass
class LoggingConfig:
    """Logging and output configuration"""
    log_dir: str = "runs"
    model_dir: str = "models"
    evaluation_dir: str = "evaluation_results"
    save_plots: bool = True
    tensorboard: bool = True
    wandb: bool = False  # Set to True to use Weights & Biases

@dataclass
class SystemConfig:
    """System and hardware configuration"""
    device: str = "auto"  # auto, cuda, cpu
    mixed_precision: bool = True
    compile_model: bool = False  # PyTorch 2.0 compilation
    deterministic: bool = False  # For reproducibility

class Config:
    """Main configuration class combining all configs"""
    
    def __init__(self):
        self.data = DataConfig()
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.augmentation = AugmentationConfig()
        self.logging = LoggingConfig()
        self.system = SystemConfig()
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary"""
        return {
            'data': self.data.__dict__,
            'model': self.model.__dict__,
            'training': self.training.__dict__,
            'augmentation': self.augmentation.__dict__,
            'logging': self.logging.__dict__,
            'system': self.system.__dict__
        }
    
    def update_from_dict(self, config_dict: Dict[str, Any]):
        """Update config from dictionary"""
        for section, values in config_dict.items():
            if hasattr(self, section):
                section_obj = getattr(self, section)
                for key, value in values.items():
                    if hasattr(section_obj, key):
                        setattr(section_obj, key, value)
    
    def save(self, filepath: str):
        """Save config to JSON file"""
        import json
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def load(self, filepath: str):
        """Load config from JSON file"""
        import json
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        self.update_from_dict(config_dict)

# Preset configurations for different scenarios
def get_rtx3050_config() -> Config:
    """Optimized configuration for RTX 3050"""
    config = Config()
    
    # Data config
    config.data.batch_size = 32
    config.data.num_workers = 4
    config.data.image_size = 224
    
    # Model config
    config.model.model_name = "efficientnetv2_s"
    
    # Training config
    config.training.epochs = 100
    config.training.learning_rate = 0.001
    config.training.use_amp = True
    config.training.patience = 15
    
    return config

def get_high_accuracy_config() -> Config:
    """Configuration optimized for maximum accuracy"""
    config = Config()
    
    # Data config
    config.data.batch_size = 16  # Smaller batch for larger model
    config.data.image_size = 384  # Higher resolution
    
    # Model config
    config.model.model_name = "efficientnetv2_m"
    config.model.dropout_rate = 0.3
    
    # Training config
    config.training.epochs = 150
    config.training.learning_rate = 0.0005
    config.training.patience = 20
    
    # Augmentation config
    config.augmentation.color_prob = 0.95
    config.augmentation.advanced_prob = 0.6
    
    return config

def get_fast_training_config() -> Config:
    """Configuration optimized for fast training"""
    config = Config()
    
    # Data config
    config.data.batch_size = 64
    config.data.image_size = 192
    config.data.num_workers = 8
    
    # Model config
    config.model.model_name = "efficientnetv2_s"
    
    # Training config
    config.training.epochs = 50
    config.training.learning_rate = 0.002
    config.training.patience = 8
    
    # Augmentation config (reduced)
    config.augmentation.color_prob = 0.7
    config.augmentation.advanced_prob = 0.2
    
    return config

def get_testing_config() -> Config:
    """Configuration for quick testing"""
    config = Config()
    
    # Data config
    config.data.batch_size = 16
    config.data.image_size = 224
    
    # Model config
    config.model.model_name = "efficientnetv2_s"
    
    # Training config
    config.training.epochs = 5
    config.training.learning_rate = 0.01
    config.training.patience = 3
    
    return config

# Available presets
PRESETS = {
    'rtx3050': get_rtx3050_config,
    'high_accuracy': get_high_accuracy_config,
    'fast_training': get_fast_training_config,
    'testing': get_testing_config
}

def get_config(preset: str = 'rtx3050') -> Config:
    """Get configuration preset"""
    if preset in PRESETS:
        return PRESETS[preset]()
    else:
        print(f"Unknown preset: {preset}")
        print(f"Available presets: {list(PRESETS.keys())}")
        return Config()

if __name__ == "__main__":
    # Test configuration
    config = get_config('rtx3050')
    print("RTX 3050 Configuration:")
    print(f"Model: {config.model.model_name}")
    print(f"Batch Size: {config.data.batch_size}")
    print(f"Epochs: {config.training.epochs}")
    print(f"Learning Rate: {config.training.learning_rate}")
    print(f"Mixed Precision: {config.training.use_amp}")
    
    # Save config
    config.save('config_rtx3050.json')
    print("\nConfiguration saved to config_rtx3050.json")