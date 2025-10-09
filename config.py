"""
Configuration File for IP102 Pest Classification

Centralized configuration for easy hyperparameter tuning
"""

from pathlib import Path


class Config:
    """Main configuration class"""
    
    # ========================
    # Dataset Configuration
    # ========================
    DATA_ROOT = r'D:\Thesis-I\Dataset'
    NUM_CLASSES = 10  # First 10 classes of IP102
    IMG_SIZE = 224    # Input image size (224 for EfficientNetV2-S)
    
    # ========================
    # Model Configuration
    # ========================
    MODEL_NAME = 'tf_efficientnetv2_s'  # Options: 'tf_efficientnetv2_s', 'convnext_tiny', 'swin_tiny_patch4_window7_224'
    PRETRAINED = True
    DROPOUT_RATE = 0.3
    
    # ========================
    # Training Configuration
    # ========================
    BATCH_SIZE = 32           # Optimal for RTX 3050 (4GB VRAM)
    NUM_EPOCHS = 100
    NUM_WORKERS = 4           # Data loading workers
    
    # ========================
    # Optimizer Configuration
    # ========================
    LEARNING_RATE = 3e-4      # Initial learning rate
    WEIGHT_DECAY = 1e-4       # L2 regularization
    MIN_LR = 1e-6             # Minimum learning rate for scheduler
    
    # ========================
    # Scheduler Configuration
    # ========================
    T_0 = 10                  # Cosine annealing restart period
    T_MULT = 1                # Period multiplier
    
    # ========================
    # Regularization
    # ========================
    LABEL_SMOOTHING = 0.1     # Label smoothing factor
    GRAD_CLIP = 1.0           # Gradient clipping max norm
    
    # ========================
    # Early Stopping
    # ========================
    PATIENCE = 15             # Early stopping patience
    MIN_DELTA = 0.001         # Minimum improvement threshold
    
    # ========================
    # Mixed Precision Training
    # ========================
    USE_AMP = True            # Automatic Mixed Precision (FP16)
    
    # ========================
    # Paths Configuration
    # ========================
    CHECKPOINT_DIR = Path(r'D:\Thesis-I\Dataset\models')
    LOG_DIR = Path(r'D:\Thesis-I\Dataset\logs')
    RESULTS_DIR = Path(r'D:\Thesis-I\Dataset\results')
    
    # ========================
    # Evaluation Configuration
    # ========================
    USE_TTA = False           # Test-Time Augmentation
    
    # ========================
    # Reproducibility
    # ========================
    SEED = 42
    
    @classmethod
    def display(cls):
        """Display all configuration parameters"""
        print("\n" + "="*80)
        print("CONFIGURATION PARAMETERS")
        print("="*80)
        
        sections = {
            'Dataset': ['DATA_ROOT', 'NUM_CLASSES', 'IMG_SIZE'],
            'Model': ['MODEL_NAME', 'PRETRAINED', 'DROPOUT_RATE'],
            'Training': ['BATCH_SIZE', 'NUM_EPOCHS', 'NUM_WORKERS'],
            'Optimizer': ['LEARNING_RATE', 'WEIGHT_DECAY', 'MIN_LR'],
            'Scheduler': ['T_0', 'T_MULT'],
            'Regularization': ['LABEL_SMOOTHING', 'GRAD_CLIP'],
            'Early Stopping': ['PATIENCE', 'MIN_DELTA'],
            'Mixed Precision': ['USE_AMP'],
            'Paths': ['CHECKPOINT_DIR', 'LOG_DIR', 'RESULTS_DIR'],
            'Evaluation': ['USE_TTA'],
            'Reproducibility': ['SEED']
        }
        
        for section, params in sections.items():
            print(f"\n{section}:")
            print("-" * 40)
            for param in params:
                value = getattr(cls, param)
                print(f"  {param:20} = {value}")
        
        print("\n" + "="*80 + "\n")
    
    @classmethod
    def to_dict(cls):
        """Convert config to dictionary"""
        return {
            # Dataset
            'data_root': cls.DATA_ROOT,
            'num_classes': cls.NUM_CLASSES,
            'img_size': cls.IMG_SIZE,
            
            # Model
            'model_name': cls.MODEL_NAME,
            'pretrained': cls.PRETRAINED,
            'dropout_rate': cls.DROPOUT_RATE,
            
            # Training
            'batch_size': cls.BATCH_SIZE,
            'num_epochs': cls.NUM_EPOCHS,
            'num_workers': cls.NUM_WORKERS,
            
            # Optimizer
            'learning_rate': cls.LEARNING_RATE,
            'weight_decay': cls.WEIGHT_DECAY,
            'min_lr': cls.MIN_LR,
            
            # Scheduler
            'T_0': cls.T_0,
            
            # Regularization
            'label_smoothing': cls.LABEL_SMOOTHING,
            
            # Early Stopping
            'patience': cls.PATIENCE,
            'min_delta': cls.MIN_DELTA,
            
            # Mixed Precision
            'use_amp': cls.USE_AMP,
            
            # Paths
            'checkpoint_dir': cls.CHECKPOINT_DIR,
            'log_dir': cls.LOG_DIR,
            'results_dir': cls.RESULTS_DIR,
            
            # Evaluation
            'use_tta': cls.USE_TTA,
            
            # Reproducibility
            'seed': cls.SEED
        }


# Alternative configurations for experimentation

class ConfigFast(Config):
    """Fast training configuration for quick experiments"""
    BATCH_SIZE = 64
    IMG_SIZE = 224
    NUM_EPOCHS = 50
    LEARNING_RATE = 5e-4


class ConfigHighAccuracy(Config):
    """High accuracy configuration (slower but better results)"""
    IMG_SIZE = 384
    BATCH_SIZE = 16  # Smaller due to larger images
    NUM_EPOCHS = 150
    LEARNING_RATE = 1e-4
    PATIENCE = 20
    MODEL_NAME = 'tf_efficientnetv2_m'


class ConfigConvNeXt(Config):
    """Configuration for ConvNeXt architecture"""
    MODEL_NAME = 'convnext_tiny'
    IMG_SIZE = 224
    LEARNING_RATE = 2e-4
    BATCH_SIZE = 32


class ConfigSwinTransformer(Config):
    """Configuration for Swin Transformer"""
    MODEL_NAME = 'swin_tiny_patch4_window7_224'
    IMG_SIZE = 224
    LEARNING_RATE = 2e-4
    BATCH_SIZE = 24  # Slightly smaller due to attention mechanism


if __name__ == "__main__":
    # Display default configuration
    Config.display()
    
    # Show alternative configurations
    print("\nALTERNATIVE CONFIGURATIONS:")
    print("="*80)
    
    print("\n1. Fast Training (ConfigFast):")
    print(f"   - Batch Size: {ConfigFast.BATCH_SIZE}")
    print(f"   - Image Size: {ConfigFast.IMG_SIZE}")
    print(f"   - Epochs: {ConfigFast.NUM_EPOCHS}")
    
    print("\n2. High Accuracy (ConfigHighAccuracy):")
    print(f"   - Model: {ConfigHighAccuracy.MODEL_NAME}")
    print(f"   - Image Size: {ConfigHighAccuracy.IMG_SIZE}")
    print(f"   - Epochs: {ConfigHighAccuracy.NUM_EPOCHS}")
    
    print("\n3. ConvNeXt (ConfigConvNeXt):")
    print(f"   - Model: {ConfigConvNeXt.MODEL_NAME}")
    print(f"   - Learning Rate: {ConfigConvNeXt.LEARNING_RATE}")
    
    print("\n4. Swin Transformer (ConfigSwinTransformer):")
    print(f"   - Model: {ConfigSwinTransformer.MODEL_NAME}")
    print(f"   - Batch Size: {ConfigSwinTransformer.BATCH_SIZE}")
    
    print("\n" + "="*80)
