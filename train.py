#!/usr/bin/env python3
"""
Advanced Training Script for Pest Image Classification
Implements mixed precision training, early stopping, and comprehensive logging
"""

import os
import time
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import create_data_loaders, IP102PestDataset
from model import create_model, LabelSmoothingCrossEntropy, FocalLoss, count_parameters
from evaluate import evaluate_model, plot_confusion_matrix, plot_training_curves

class EarlyStopping:
    """Early stopping utility to prevent overfitting"""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, restore_best_weights: bool = True):
        self.patience = patience
        self.min_delta = min_delta
        self.restore_best_weights = restore_best_weights
        self.best_score = None
        self.counter = 0
        self.best_weights = None
        
    def __call__(self, val_score: float, model: nn.Module) -> bool:
        if self.best_score is None:
            self.best_score = val_score
            self.save_checkpoint(model)
        elif val_score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                if self.restore_best_weights:
                    model.load_state_dict(self.best_weights)
                return True
        else:
            self.best_score = val_score
            self.counter = 0
            self.save_checkpoint(model)
        
        return False
    
    def save_checkpoint(self, model: nn.Module):
        """Save model checkpoint"""
        self.best_weights = model.state_dict().copy()


class LRScheduler:
    """Learning rate scheduler with warmup and cosine annealing"""
    
    def __init__(self, optimizer, warmup_epochs: int, total_epochs: int, base_lr: float, min_lr: float = 1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.current_epoch = 0
        
    def step(self, epoch: int):
        """Update learning rate"""
        self.current_epoch = epoch
        
        if epoch < self.warmup_epochs:
            # Warmup phase
            lr = self.base_lr * (epoch + 1) / self.warmup_epochs
        else:
            # Cosine annealing phase
            progress = (epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        return lr


class PestTrainer:
    """Advanced trainer for pest classification"""
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        test_loader,
        device: torch.device,
        config: Dict
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.config = config
        
        # Move model to device
        self.model = self.model.to(device)
        
        # Setup loss function
        self.criterion = self._setup_criterion()
        
        # Setup optimizer
        self.optimizer = self._setup_optimizer()
        
        # Setup scheduler
        self.scheduler = LRScheduler(
            self.optimizer,
            warmup_epochs=config.get('warmup_epochs', 5),
            total_epochs=config.get('epochs', 100),
            base_lr=config.get('learning_rate', 0.001),
            min_lr=config.get('min_lr', 1e-6)
        )
        
        # Setup mixed precision training
        self.scaler = GradScaler() if config.get('use_amp', True) else None
        
        # Setup early stopping
        self.early_stopping = EarlyStopping(
            patience=config.get('patience', 15),
            min_delta=config.get('min_delta', 0.001)
        )
        
        # Setup logging
        self.writer = SummaryWriter(log_dir=config.get('log_dir', 'runs/pest_classification'))
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        
        # Best metrics
        self.best_val_acc = 0.0
        self.best_epoch = 0
    
    def _setup_criterion(self) -> nn.Module:
        """Setup loss function"""
        loss_type = self.config.get('loss_type', 'cross_entropy')
        
        if loss_type == 'label_smoothing':
            return LabelSmoothingCrossEntropy(smoothing=self.config.get('label_smoothing', 0.1))
        elif loss_type == 'focal':
            return FocalLoss(
                alpha=self.config.get('focal_alpha', 1.0),
                gamma=self.config.get('focal_gamma', 2.0)
            )
        else:
            return nn.CrossEntropyLoss()
    
    def _setup_optimizer(self) -> optim.Optimizer:
        """Setup optimizer"""
        optimizer_type = self.config.get('optimizer', 'adamw')
        lr = self.config.get('learning_rate', 0.001)
        weight_decay = self.config.get('weight_decay', 0.01)
        
        if optimizer_type == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                betas=(0.9, 0.999)
            )
        elif optimizer_type == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                momentum=0.9,
                nesterov=True
            )
        else:
            return optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
    
    def train_epoch(self, epoch: int) -> Tuple[float, float]:
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config.get("epochs", 100)}')
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass with mixed precision
            if self.scaler:
                with autocast():
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                # Backward pass with scaling
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                loss.backward()
                self.optimizer.step()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100.*correct/total:.2f}%'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate_epoch(self, epoch: int) -> Tuple[float, float]:
        """Validate for one epoch"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(self.val_loader, desc='Validation'):
                images, labels = images.to(self.device), labels.to(self.device)
                
                if self.scaler:
                    with autocast():
                        outputs = self.model(images)
                        loss = self.criterion(outputs, labels)
                else:
                    outputs = self.model(images)
                    loss = self.criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self) -> Dict:
        """Main training loop"""
        print(f"Starting training for {self.config.get('epochs', 100)} epochs...")
        print(f"Model: {self.config.get('model_name', 'efficientnetv2_s')}")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.scaler is not None}")
        
        start_time = time.time()
        
        for epoch in range(self.config.get('epochs', 100)):
            # Update learning rate
            current_lr = self.scheduler.step(epoch)
            
            # Train
            train_loss, train_acc = self.train_epoch(epoch)
            
            # Validate
            val_loss, val_acc = self.validate_epoch(epoch)
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            # Log to tensorboard
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/Val', val_acc, epoch)
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)
            
            # Print epoch results
            print(f'Epoch {epoch+1:3d}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, '
                  f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%, LR: {current_lr:.6f}')
            
            # Check for best model
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.save_model(f"best_model_epoch_{epoch+1}.pth")
            
            # Early stopping
            if self.early_stopping(val_acc, self.model):
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        training_time = time.time() - start_time
        print(f"\nTraining completed in {training_time:.2f} seconds")
        print(f"Best validation accuracy: {self.best_val_acc:.2f}% at epoch {self.best_epoch+1}")
        
        # Save final model
        self.save_model("final_model.pth")
        
        # Close tensorboard writer
        self.writer.close()
        
        return self.history
    
    def save_model(self, filename: str):
        """Save model checkpoint"""
        model_dir = Path(self.config.get('model_dir', 'models'))
        model_dir.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': self.best_epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_acc': self.best_val_acc,
            'config': self.config,
            'history': self.history
        }
        
        torch.save(checkpoint, model_dir / filename)
        print(f"Model saved to {model_dir / filename}")
    
    def load_model(self, filename: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filename, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.best_val_acc = checkpoint['best_val_acc']
        print(f"Model loaded from {filename}")


def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train Pest Classification Model')
    parser.add_argument('--data_dir', type=str, default=r'D:\Thesis-I\Dataset',
                       help='Path to dataset directory')
    parser.add_argument('--model_name', type=str, default='efficientnetv2_s',
                       help='Model architecture name')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loader workers')
    parser.add_argument('--image_size', type=int, default=224,
                       help='Input image size')
    parser.add_argument('--first_n_classes', type=int, default=10,
                       help='Number of classes to use')
    parser.add_argument('--use_amp', action='store_true', default=True,
                       help='Use automatic mixed precision')
    parser.add_argument('--patience', type=int, default=15,
                       help='Early stopping patience')
    parser.add_argument('--model_dir', type=str, default='models',
                       help='Directory to save models')
    parser.add_argument('--log_dir', type=str, default='runs',
                       help='Directory for tensorboard logs')
    
    args = parser.parse_args()
    
    # Check CUDA availability
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if not torch.cuda.is_available():
        print("Warning: CUDA not available. Training will be slow on CPU.")
    
    # Create data loaders
    print("Loading dataset...")
    train_loader, val_loader, test_loader, train_dataset = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        first_n_classes=args.first_n_classes,
        train_augment=True
    )
    
    # Create model
    print("Creating model...")
    model = create_model(
        model_name=args.model_name,
        num_classes=args.first_n_classes,
        pretrained=True,
        dropout_rate=0.2
    )
    
    # Print model info
    params = count_parameters(model)
    print(f"Model parameters: {params['total']:,} total, {params['trainable']:,} trainable")
    
    # Training configuration
    config = {
        'model_name': args.model_name,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.learning_rate,
        'weight_decay': 0.01,
        'optimizer': 'adamw',
        'loss_type': 'label_smoothing',
        'label_smoothing': 0.1,
        'use_amp': args.use_amp,
        'patience': args.patience,
        'min_delta': 0.001,
        'warmup_epochs': 5,
        'min_lr': 1e-6,
        'model_dir': args.model_dir,
        'log_dir': args.log_dir,
        'num_classes': args.first_n_classes,
        'image_size': args.image_size
    }
    
    # Create trainer
    trainer = PestTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        device=device,
        config=config
    )
    
    # Train model
    history = trainer.train()
    
    # Plot training curves
    plot_training_curves(history, save_path='training_curves.png')
    
    # Final evaluation on test set
    print("\nEvaluating on test set...")
    test_metrics = evaluate_model(trainer.model, test_loader, device, class_names=train_dataset.class_names)
    
    print(f"\nFinal Test Results:")
    print(f"Accuracy: {test_metrics['accuracy']:.2f}%")
    print(f"F1 Score: {test_metrics['f1_score']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall: {test_metrics['recall']:.4f}")
    
    # Save results
    results = {
        'config': config,
        'history': history,
        'test_metrics': test_metrics,
        'best_val_acc': trainer.best_val_acc,
        'best_epoch': trainer.best_epoch
    }
    
    with open('training_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nTraining completed! Results saved to training_results.json")
    print(f"Best model saved to {args.model_dir}/best_model_epoch_{trainer.best_epoch+1}.pth")


if __name__ == "__main__":
    main()