"""
Advanced Training Script for Pest Classification
Implements state-of-the-art training techniques for >99% accuracy on IP102 dataset.
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
import torchmetrics
from torchmetrics import Accuracy, Precision, Recall, F1Score

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import wandb  # Optional for advanced logging

from dataset import create_data_loaders
from model import create_model, get_model_info, MODEL_CONFIGS

class EarlyStopping:
    """Early stopping to prevent overfitting"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_loss = float('inf')
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_loss: float, model: nn.Module) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
            if self.restore_best_weights:
                self.best_weights = model.state_dict().copy()
        else:
            self.counter += 1
            
        if self.counter >= self.patience:
            if self.restore_best_weights and self.best_weights:
                model.load_state_dict(self.best_weights)
            return True
        return False

class MetricsTracker:
    """Track and compute training metrics"""
    
    def __init__(self, num_classes: int, device: torch.device):
        self.device = device
        self.num_classes = num_classes
        
        # Initialize metrics
        self.train_acc = Accuracy(task='multiclass', num_classes=num_classes).to(device)
        self.val_acc = Accuracy(task='multiclass', num_classes=num_classes).to(device)
        self.val_precision = Precision(task='multiclass', num_classes=num_classes, average='macro').to(device)
        self.val_recall = Recall(task='multiclass', num_classes=num_classes, average='macro').to(device)
        self.val_f1 = F1Score(task='multiclass', num_classes=num_classes, average='macro').to(device)
        
        # History tracking
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'val_precision': [],
            'val_recall': [],
            'val_f1': [],
            'lr': []
        }
    
    def update_train(self, preds: torch.Tensor, targets: torch.Tensor):
        """Update training metrics"""
        self.train_acc.update(preds, targets)
    
    def update_val(self, preds: torch.Tensor, targets: torch.Tensor):
        """Update validation metrics"""
        self.val_acc.update(preds, targets)
        self.val_precision.update(preds, targets)
        self.val_recall.update(preds, targets)
        self.val_f1.update(preds, targets)
    
    def compute_and_reset_train(self) -> Dict[str, float]:
        """Compute and reset training metrics"""
        acc = self.train_acc.compute().item()
        self.train_acc.reset()
        return {'accuracy': acc}
    
    def compute_and_reset_val(self) -> Dict[str, float]:
        """Compute and reset validation metrics"""
        metrics = {
            'accuracy': self.val_acc.compute().item(),
            'precision': self.val_precision.compute().item(),
            'recall': self.val_recall.compute().item(),
            'f1': self.val_f1.compute().item()
        }
        
        # Reset metrics
        self.val_acc.reset()
        self.val_precision.reset()
        self.val_recall.reset()
        self.val_f1.reset()
        
        return metrics
    
    def log_epoch(self, epoch: int, train_loss: float, train_metrics: Dict, 
                  val_loss: float, val_metrics: Dict, lr: float):
        """Log metrics for an epoch"""
        self.history['train_loss'].append(train_loss)
        self.history['train_acc'].append(train_metrics['accuracy'])
        self.history['val_loss'].append(val_loss)
        self.history['val_acc'].append(val_metrics['accuracy'])
        self.history['val_precision'].append(val_metrics['precision'])
        self.history['val_recall'].append(val_metrics['recall'])
        self.history['val_f1'].append(val_metrics['f1'])
        self.history['lr'].append(lr)

class PestTrainer:
    """Advanced trainer for pest classification"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        device: torch.device,
        config: Dict
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        
        # Initialize optimizer
        self.optimizer = self._create_optimizer()
        
        # Initialize scheduler
        self.scheduler = self._create_scheduler()
        
        # Initialize loss function with label smoothing
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Initialize mixed precision scaler
        self.scaler = GradScaler() if config.get('use_amp', True) else None
        
        # Initialize metrics tracker
        self.metrics = MetricsTracker(config['num_classes'], device)
        
        # Initialize early stopping
        self.early_stopping = EarlyStopping(
            patience=config.get('patience', 15),
            min_delta=config.get('min_delta', 0.001)
        )
        
        # Create output directory
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Best model tracking
        self.best_val_acc = 0.0
        self.best_model_path = self.output_dir / 'best_model.pth'
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer with advanced settings"""
        optimizer_name = self.config.get('optimizer', 'adamw')
        lr = self.config.get('learning_rate', 1e-3)
        weight_decay = self.config.get('weight_decay', 1e-4)
        
        if optimizer_name.lower() == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                betas=(0.9, 0.999),
                eps=1e-8
            )
        elif optimizer_name.lower() == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=lr,
                momentum=0.9,
                weight_decay=weight_decay,
                nesterov=True
            )
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    
    def _create_scheduler(self):
        """Create learning rate scheduler"""
        scheduler_name = self.config.get('scheduler', 'cosine')
        
        if scheduler_name.lower() == 'cosine':
            return CosineAnnealingLR(
                self.optimizer,
                T_max=self.config['epochs'],
                eta_min=1e-6
            )
        elif scheduler_name.lower() == 'onecycle':
            return OneCycleLR(
                self.optimizer,
                max_lr=self.config.get('learning_rate', 1e-3),
                epochs=self.config['epochs'],
                steps_per_epoch=len(self.train_loader)
            )
        else:
            return None
    
    def train_epoch(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config["epochs"]} [Train]')
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images, targets = images.to(self.device), targets.to(self.device)
            
            self.optimizer.zero_grad()
            
            # Mixed precision forward pass
            if self.scaler:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, targets)
                
                # Backward pass with scaling
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                loss.backward()
                self.optimizer.step()
            
            # Update metrics
            preds = torch.argmax(outputs, dim=1)
            self.metrics.update_train(preds, targets)
            
            total_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{total_loss/(batch_idx+1):.4f}'
            })
            
            # Update scheduler if OneCycleLR
            if isinstance(self.scheduler, OneCycleLR):
                self.scheduler.step()
        
        avg_loss = total_loss / len(self.train_loader)
        train_metrics = self.metrics.compute_and_reset_train()
        
        return avg_loss, train_metrics
    
    def validate_epoch(self, epoch: int) -> Tuple[float, Dict[str, float]]:
        """Validate for one epoch"""
        self.model.eval()
        total_loss = 0.0
        
        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch+1}/{self.config["epochs"]} [Val]')
        
        with torch.no_grad():
            for batch_idx, (images, targets) in enumerate(pbar):
                images, targets = images.to(self.device), targets.to(self.device)
                
                if self.scaler:
                    with autocast():
                        outputs = self.model(images)
                        loss = self.criterion(outputs, targets)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, targets)
                
                # Update metrics
                preds = torch.argmax(outputs, dim=1)
                self.metrics.update_val(preds, targets)
                
                total_loss += loss.item()
                
                # Update progress bar
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Avg Loss': f'{total_loss/(batch_idx+1):.4f}'
                })
        
        avg_loss = total_loss / len(self.val_loader)
        val_metrics = self.metrics.compute_and_reset_val()
        
        return avg_loss, val_metrics
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'scaler_state_dict': self.scaler.state_dict() if self.scaler else None,
            'best_val_acc': self.best_val_acc,
            'config': self.config,
            'metrics_history': self.metrics.history
        }
        
        # Save latest checkpoint
        torch.save(checkpoint, self.output_dir / 'latest_checkpoint.pth')
        
        # Save best model
        if is_best:
            torch.save(checkpoint, self.best_model_path)
            print(f"✓ New best model saved with validation accuracy: {self.best_val_acc:.4f}")
    
    def train(self) -> Dict:
        """Main training loop"""
        print(f"Starting training for {self.config['epochs']} epochs...")
        print(f"Model: {self.model.__class__.__name__}")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.scaler is not None}")
        
        start_time = time.time()
        
        for epoch in range(self.config['epochs']):
            # Training phase
            train_loss, train_metrics = self.train_epoch(epoch)
            
            # Validation phase
            val_loss, val_metrics = self.validate_epoch(epoch)
            
            # Update scheduler (except OneCycleLR which updates per batch)
            if self.scheduler and not isinstance(self.scheduler, OneCycleLR):
                self.scheduler.step()
            
            # Get current learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Log metrics
            self.metrics.log_epoch(epoch, train_loss, train_metrics, val_loss, val_metrics, current_lr)
            
            # Print epoch results
            print(f"\nEpoch {epoch+1}/{self.config['epochs']}:")
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_metrics['accuracy']:.4f}")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_metrics['accuracy']:.4f}")
            print(f"  Val Precision: {val_metrics['precision']:.4f}, Val Recall: {val_metrics['recall']:.4f}")
            print(f"  Val F1: {val_metrics['f1']:.4f}, LR: {current_lr:.6f}")
            
            # Save best model
            is_best = val_metrics['accuracy'] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics['accuracy']
            
            self.save_checkpoint(epoch, is_best)
            
            # Early stopping check
            if self.early_stopping(val_loss, self.model):
                print(f"\nEarly stopping triggered at epoch {epoch+1}")
                break
        
        training_time = time.time() - start_time
        print(f"\nTraining completed in {training_time/3600:.2f} hours")
        print(f"Best validation accuracy: {self.best_val_acc:.4f}")
        
        return self.metrics.history
    
    def plot_training_history(self):
        """Plot training history"""
        history = self.metrics.history
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training History', fontsize=16)
        
        # Loss plot
        axes[0, 0].plot(history['train_loss'], label='Train Loss', color='blue')
        axes[0, 0].plot(history['val_loss'], label='Val Loss', color='red')
        axes[0, 0].set_title('Loss')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Accuracy plot
        axes[0, 1].plot(history['train_acc'], label='Train Acc', color='blue')
        axes[0, 1].plot(history['val_acc'], label='Val Acc', color='red')
        axes[0, 1].set_title('Accuracy')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Metrics plot
        axes[1, 0].plot(history['val_precision'], label='Precision', color='green')
        axes[1, 0].plot(history['val_recall'], label='Recall', color='orange')
        axes[1, 0].plot(history['val_f1'], label='F1 Score', color='purple')
        axes[1, 0].set_title('Validation Metrics')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # Learning rate plot
        axes[1, 1].plot(history['lr'], label='Learning Rate', color='brown')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_yscale('log')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'training_history.png', dpi=300, bbox_inches='tight')
        plt.show()

def get_optimal_config(model_type: str = 'efficientnetv2') -> Dict:
    """Get optimal training configuration for >99% accuracy"""
    
    base_config = {
        'num_classes': 10,
        'epochs': 100,
        'patience': 20,
        'min_delta': 0.001,
        'use_amp': True,
        'optimizer': 'adamw',
        'scheduler': 'cosine',
        'weight_decay': 1e-4,
        'output_dir': 'D:/Thesis-I/Dataset/models'
    }
    
    # Model-specific configurations optimized for RTX 3050
    model_configs = {
        'efficientnetv2': {
            'batch_size': 32,
            'learning_rate': 2e-4,
            'image_size': 224,
            'variant': 's'
        },
        'convnext': {
            'batch_size': 24,
            'learning_rate': 1e-4,
            'image_size': 224,
            'variant': 'tiny'
        },
        'swin': {
            'batch_size': 20,
            'learning_rate': 1e-4,
            'image_size': 224,
            'variant': 'tiny_patch4_window7_224'
        }
    }
    
    config = {**base_config, **model_configs.get(model_type, model_configs['efficientnetv2'])}
    config['model_type'] = model_type
    
    return config

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train Pest Classification Model')
    parser.add_argument('--data_dir', type=str, default='D:/Thesis-I/Dataset',
                       help='Path to dataset directory')
    parser.add_argument('--model_type', type=str, default='efficientnetv2',
                       choices=['efficientnetv2', 'convnext', 'swin'],
                       help='Model architecture to use')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size (auto-selected if not specified)')
    parser.add_argument('--learning_rate', type=float, default=None,
                       help='Learning rate (auto-selected if not specified)')
    parser.add_argument('--output_dir', type=str, default='D:/Thesis-I/Dataset/models',
                       help='Output directory for models and logs')
    
    args = parser.parse_args()
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        print("✗ CUDA not available. Please run cuda_check.py first.")
        sys.exit(1)
    
    device = torch.device('cuda')
    print(f"✓ Using device: {device}")
    print(f"✓ GPU: {torch.cuda.get_device_name()}")
    
    # Get optimal configuration
    config = get_optimal_config(args.model_type)
    
    # Override with command line arguments
    if args.epochs:
        config['epochs'] = args.epochs
    if args.batch_size:
        config['batch_size'] = args.batch_size
    if args.learning_rate:
        config['learning_rate'] = args.learning_rate
    if args.output_dir:
        config['output_dir'] = args.output_dir
    
    print(f"\nTraining Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Create data loaders
    print(f"\nLoading dataset from: {args.data_dir}")
    train_loader, val_loader, test_loader = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=config['batch_size'],
        num_workers=4,
        image_size=config['image_size'],
        num_classes=config['num_classes']
    )
    
    # Create model
    print(f"\nCreating {args.model_type} model...")
    model = create_model(
        model_type=config['model_type'],
        num_classes=config['num_classes'],
        variant=config.get('variant', 's')
    )
    
    # Print model info
    model_info = get_model_info(model)
    print(f"Model Info:")
    for key, value in model_info.items():
        print(f"  {key}: {value}")
    
    # Create trainer
    trainer = PestTrainer(model, train_loader, val_loader, device, config)
    
    # Start training
    history = trainer.train()
    
    # Plot training history
    trainer.plot_training_history()
    
    # Save final results
    results = {
        'best_val_accuracy': trainer.best_val_acc,
        'config': config,
        'model_info': model_info,
        'history': history
    }
    
    with open(trainer.output_dir / 'training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Training completed successfully!")
    print(f"✓ Best model saved to: {trainer.best_model_path}")
    print(f"✓ Final validation accuracy: {trainer.best_val_acc:.4f}")
    
    if trainer.best_val_acc >= 0.99:
        print("🎉 TARGET ACHIEVED: >99% accuracy reached!")
    else:
        print(f"📈 Current best: {trainer.best_val_acc:.4f} - Continue training or try different hyperparameters")

if __name__ == "__main__":
    main()