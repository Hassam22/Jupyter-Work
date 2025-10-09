"""
Training Script for IP102 Pest Classification

Features:
- Mixed Precision Training (AMP) for RTX 3050
- Early Stopping with patience
- Cosine Annealing LR Schedule with Warmup
- Model checkpointing
- TensorBoard logging
- Progress tracking with tqdm
"""

import os
import time
from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import matplotlib.pyplot as plt

from dataset import create_dataloaders
from model import create_model
from utils import (
    verify_cuda_setup, 
    EarlyStopping, 
    save_checkpoint, 
    load_checkpoint,
    plot_training_history
)


class Trainer:
    """
    Complete Training Pipeline with Modern Best Practices
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader,
        val_loader,
        device: str,
        config: Dict
    ):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        
        # Loss function with label smoothing for better generalization
        self.criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # Optimizer: AdamW with weight decay
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay'],
            betas=(0.9, 0.999)
        )
        
        # Learning rate scheduler: Cosine Annealing with Warmup
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=config['T_0'],
            T_mult=1,
            eta_min=config['min_lr']
        )
        
        # Mixed precision training
        self.scaler = GradScaler(enabled=config['use_amp'])
        
        # Early stopping
        self.early_stopping = EarlyStopping(
            patience=config['patience'],
            min_delta=config['min_delta'],
            mode='max'  # Maximize validation accuracy
        )
        
        # TensorBoard
        self.writer = SummaryWriter(log_dir=config['log_dir'])
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        
        self.best_acc = 0.0
        self.current_epoch = 0
    
    def train_epoch(self) -> Tuple[float, float]:
        """Train for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.current_epoch + 1} [Train]')
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Mixed precision forward pass
            with autocast(enabled=self.config['use_amp']):
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
            
            # Backward pass with gradient scaling
            self.scaler.scale(loss).backward()
            
            # Gradient clipping for stability
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.scaler.step(self.optimizer)
            self.scaler.update()
            
            # Calculate accuracy
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            running_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{running_loss / (batch_idx + 1):.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    @torch.no_grad()
    def validate_epoch(self) -> Tuple[float, float]:
        """Validate for one epoch"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.val_loader, desc=f'Epoch {self.current_epoch + 1} [Val]')
        
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            
            # Forward pass
            with autocast(enabled=self.config['use_amp']):
                outputs = self.model(inputs)
                loss = self.criterion(outputs, targets)
            
            # Calculate accuracy
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            running_loss += loss.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{running_loss / (batch_idx + 1):.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def train(self, num_epochs: int):
        """Complete training loop"""
        print(f"\n{'='*60}")
        print(f"Starting Training for {num_epochs} epochs")
        print(f"Device: {self.device}")
        print(f"Mixed Precision: {self.config['use_amp']}")
        print(f"Initial LR: {self.config['learning_rate']}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        
        for epoch in range(num_epochs):
            self.current_epoch = epoch
            
            # Train
            train_loss, train_acc = self.train_epoch()
            
            # Validate
            val_loss, val_acc = self.validate_epoch()
            
            # Update LR scheduler
            self.scheduler.step()
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            # TensorBoard logging
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/val', val_acc, epoch)
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)
            
            # Print epoch summary
            print(f"\nEpoch {epoch + 1}/{num_epochs}")
            print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
            print(f"LR: {current_lr:.6f}")
            
            # Save best model
            if val_acc > self.best_acc:
                self.best_acc = val_acc
                save_checkpoint(
                    self.model,
                    self.optimizer,
                    epoch,
                    val_acc,
                    self.config['checkpoint_dir'] / 'best_model.pth'
                )
                print(f"✓ New best model saved! Val Acc: {val_acc:.2f}%")
            
            # Early stopping check
            self.early_stopping(val_acc)
            if self.early_stopping.early_stop:
                print(f"\n⚠ Early stopping triggered at epoch {epoch + 1}")
                print(f"Best Val Acc: {self.best_acc:.2f}%")
                break
        
        # Training complete
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"Training Complete!")
        print(f"Total Time: {total_time / 60:.2f} minutes")
        print(f"Best Val Accuracy: {self.best_acc:.2f}%")
        print(f"{'='*60}\n")
        
        # Save final model
        save_checkpoint(
            self.model,
            self.optimizer,
            epoch,
            val_acc,
            self.config['checkpoint_dir'] / 'final_model.pth'
        )
        
        # Plot and save training history
        plot_training_history(self.history, self.config['checkpoint_dir'])
        
        self.writer.close()
        
        return self.history


def main():
    """Main training function"""
    
    # Configuration
    config = {
        # Dataset
        'data_root': r'D:\Thesis-I\Dataset',
        'num_classes': 10,
        'img_size': 224,
        
        # Model
        'model_name': 'tf_efficientnetv2_s',  # Best choice for pest classification
        'pretrained': True,
        
        # Training
        'batch_size': 32,  # Optimal for RTX 3050 (4GB VRAM)
        'num_epochs': 100,
        'learning_rate': 3e-4,  # Optimal for fine-tuning
        'weight_decay': 1e-4,
        'min_lr': 1e-6,
        'T_0': 10,  # Cosine annealing period
        
        # Regularization
        'label_smoothing': 0.1,
        
        # Early stopping
        'patience': 15,
        'min_delta': 0.001,
        
        # Mixed precision
        'use_amp': True,
        
        # Data loading
        'num_workers': 4,  # Adjust based on CPU cores
        
        # Checkpointing
        'checkpoint_dir': Path(r'D:\Thesis-I\Dataset\models'),
        'log_dir': Path(r'D:\Thesis-I\Dataset\logs')
    }
    
    # Create directories
    config['checkpoint_dir'].mkdir(parents=True, exist_ok=True)
    config['log_dir'].mkdir(parents=True, exist_ok=True)
    
    # Verify CUDA setup
    device = verify_cuda_setup()
    
    # Create dataloaders
    print("\n" + "="*60)
    print("Loading Dataset...")
    print("="*60)
    
    train_loader, val_loader, test_loader = create_dataloaders(
        root_dir=config['data_root'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        img_size=config['img_size'],
        num_classes=config['num_classes']
    )
    
    # Create model
    print("\n" + "="*60)
    print("Creating Model...")
    print("="*60)
    
    model = create_model(
        num_classes=config['num_classes'],
        model_name=config['model_name'],
        pretrained=config['pretrained'],
        device=device
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        config=config
    )
    
    # Train
    history = trainer.train(num_epochs=config['num_epochs'])
    
    print("\n✅ Training script completed successfully!")
    print(f"Best model saved to: {config['checkpoint_dir'] / 'best_model.pth'}")
    print(f"Training logs saved to: {config['log_dir']}")


if __name__ == "__main__":
    main()
