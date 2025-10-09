"""
Utility Functions for IP102 Pest Classification

Includes:
- CUDA verification
- Early stopping
- Checkpoint saving/loading
- Visualization utilities
"""

import os
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns


def verify_cuda_setup() -> str:
    """
    Verify CUDA setup and print GPU information
    
    Returns:
        Device string ('cuda' or 'cpu')
    """
    print("\n" + "="*80)
    print("CUDA SETUP VERIFICATION")
    print("="*80)
    
    if torch.cuda.is_available():
        device = 'cuda'
        print(f"✓ CUDA Available: {torch.cuda.is_available()}")
        print(f"✓ CUDA Version: {torch.version.cuda}")
        print(f"✓ PyTorch Version: {torch.__version__}")
        print(f"✓ Device Count: {torch.cuda.device_count()}")
        print(f"✓ Current Device: {torch.cuda.current_device()}")
        print(f"✓ Device Name: {torch.cuda.get_device_name(0)}")
        
        # GPU Memory
        total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"✓ Total GPU Memory: {total_memory:.2f} GB")
        
        # Check for mixed precision support
        print(f"✓ Mixed Precision (AMP) Supported: {torch.cuda.is_available()}")
        
        # Set optimal settings for RTX 3050
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"✓ cuDNN Benchmark: Enabled")
        print(f"✓ TF32 Mode: Enabled (for RTX 3050)")
        
    else:
        device = 'cpu'
        print("⚠ CUDA not available, using CPU")
        print("  This will be significantly slower for training!")
    
    print("="*80 + "\n")
    
    return device


class EarlyStopping:
    """
    Early Stopping to prevent overfitting
    
    Args:
        patience: Number of epochs to wait before stopping
        min_delta: Minimum change to qualify as improvement
        mode: 'min' for loss, 'max' for accuracy
    """
    
    def __init__(
        self, 
        patience: int = 10,
        min_delta: float = 0.0,
        mode: str = 'max'
    ):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float):
        """Check if training should stop"""
        
        if self.best_score is None:
            self.best_score = score
        elif self._is_improvement(score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
    
    def _is_improvement(self, score: float) -> bool:
        """Check if score is improved"""
        if self.mode == 'max':
            return score > self.best_score + self.min_delta
        else:
            return score < self.best_score - self.min_delta


def save_checkpoint(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_acc: float,
    save_path: Path,
    additional_info: Optional[Dict] = None
):
    """
    Save model checkpoint
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        val_acc: Validation accuracy
        save_path: Path to save checkpoint
        additional_info: Additional information to save
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'val_acc': val_acc
    }
    
    if additional_info:
        checkpoint.update(additional_info)
    
    torch.save(checkpoint, save_path)


def load_checkpoint(
    checkpoint_path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: str = 'cuda'
) -> Dict:
    """
    Load model checkpoint
    
    Args:
        checkpoint_path: Path to checkpoint file
        model: PyTorch model
        optimizer: Optimizer (optional)
        device: Device to load checkpoint on
    
    Returns:
        Checkpoint dictionary
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint


def plot_training_history(history: Dict, save_dir: Path):
    """
    Plot and save training history
    
    Args:
        history: Dictionary containing training history
        save_dir: Directory to save plots
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Loss
    axes[0, 0].plot(history['train_loss'], label='Train Loss', linewidth=2)
    axes[0, 0].plot(history['val_loss'], label='Val Loss', linewidth=2)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('Loss', fontsize=12)
    axes[0, 0].set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(alpha=0.3)
    
    # Plot 2: Accuracy
    axes[0, 1].plot(history['train_acc'], label='Train Accuracy', linewidth=2)
    axes[0, 1].plot(history['val_acc'], label='Val Accuracy', linewidth=2)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0, 1].set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(alpha=0.3)
    
    # Plot 3: Learning Rate
    axes[1, 0].plot(history['lr'], linewidth=2, color='green')
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('Learning Rate', fontsize=12)
    axes[1, 0].set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
    axes[1, 0].grid(alpha=0.3)
    axes[1, 0].set_yscale('log')
    
    # Plot 4: Loss Delta
    train_val_gap = np.array(history['train_loss']) - np.array(history['val_loss'])
    axes[1, 1].plot(train_val_gap, linewidth=2, color='purple')
    axes[1, 1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
    axes[1, 1].set_xlabel('Epoch', fontsize=12)
    axes[1, 1].set_ylabel('Train Loss - Val Loss', fontsize=12)
    axes[1, 1].set_title('Overfitting Monitor', fontsize=14, fontweight='bold')
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    
    save_path = save_dir / 'training_history.png'
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✓ Training history plot saved to: {save_path}")


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """
    Count model parameters
    
    Args:
        model: PyTorch model
    
    Returns:
        Dictionary with parameter counts
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    non_trainable_params = total_params - trainable_params
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': non_trainable_params
    }


def set_seed(seed: int = 42):
    """
    Set random seed for reproducibility
    
    Args:
        seed: Random seed value
    """
    import random
    import numpy as np
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    print(f"✓ Random seed set to: {seed}")


def get_lr(optimizer: torch.optim.Optimizer) -> float:
    """
    Get current learning rate from optimizer
    
    Args:
        optimizer: PyTorch optimizer
    
    Returns:
        Current learning rate
    """
    for param_group in optimizer.param_groups:
        return param_group['lr']


def visualize_augmentations(dataset, num_samples: int = 5, save_path: Optional[Path] = None):
    """
    Visualize augmented samples from dataset
    
    Args:
        dataset: Dataset object
        num_samples: Number of samples to visualize
        save_path: Path to save visualization (optional)
    """
    fig, axes = plt.subplots(1, num_samples, figsize=(4*num_samples, 4))
    
    for i in range(num_samples):
        image, label = dataset[i]
        
        # Denormalize
        image = image.permute(1, 2, 0).numpy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = std * image + mean
        image = np.clip(image, 0, 1)
        
        if num_samples == 1:
            ax = axes
        else:
            ax = axes[i]
        
        ax.imshow(image)
        ax.set_title(f'Class: {label}', fontsize=10)
        ax.axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"✓ Augmentation visualization saved to: {save_path}")
    else:
        plt.show()
    
    plt.close()


if __name__ == "__main__":
    # Test CUDA verification
    device = verify_cuda_setup()
    
    # Test early stopping
    early_stopping = EarlyStopping(patience=3, min_delta=0.01, mode='max')
    
    scores = [0.85, 0.87, 0.88, 0.87, 0.86, 0.85]
    for i, score in enumerate(scores):
        early_stopping(score)
        print(f"Epoch {i+1}: Score={score:.2f}, Counter={early_stopping.counter}, Stop={early_stopping.early_stop}")
        if early_stopping.early_stop:
            break
