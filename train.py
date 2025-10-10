"""
Training Pipeline for Hybrid Pooled MultiHead Attention Model
Includes advanced optimization strategies and accuracy boosting techniques
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
import time
from tqdm import tqdm
from typing import Dict, Tuple, Optional
import json

from model import create_model, ModelEMA
from dataset import create_dataloaders, MixUp, CutMix
from losses import create_loss_function, MixUpCutMixLoss
from config import Config


class GradientCentralization:
    """
    Gradient Centralization for improved optimization
    """
    @staticmethod
    def centralize_gradient(x):
        if len(x.size()) > 1:
            x.add_(-x.mean(dim=tuple(range(1, len(x.size()))), keepdim=True))


class Trainer:
    """
    Complete training pipeline with all optimizations
    """
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device(config.DEVICE)
        
        # Create directories
        os.makedirs(config.SAVE_DIR, exist_ok=True)
        os.makedirs(config.LOG_DIR, exist_ok=True)
        
        # Initialize tensorboard
        self.writer = SummaryWriter(config.LOG_DIR)
        
        # Create model
        print("Creating model...")
        self.model = create_model(
            num_classes=config.NUM_CLASSES,
            img_size=config.IMG_SIZE,
            pretrained_backbone=True
        ).to(self.device)
        
        # Model EMA
        if config.USE_MODEL_EMA:
            self.model_ema = ModelEMA(self.model, decay=config.EMA_DECAY)
        else:
            self.model_ema = None
        
        # Load data
        print("Loading data...")
        self.train_loader, self.val_loader, self.test_loader, self.class_weights = \
            create_dataloaders(
                data_root=config.DATA_ROOT,
                batch_size=config.BATCH_SIZE,
                num_classes=config.NUM_CLASSES,
                img_size=config.IMG_SIZE,
                num_workers=config.NUM_WORKERS,
                use_weighted_sampler=True
            )
        
        # Loss function
        self.criterion = create_loss_function(
            num_classes=config.NUM_CLASSES,
            class_weights=self.class_weights,
            focal_gamma=config.FOCAL_LOSS_GAMMA,
            label_smoothing=config.LABEL_SMOOTHING
        ).to(self.device)
        
        # MixUp and CutMix
        self.mixup = MixUp(alpha=config.MIXUP_ALPHA)
        self.cutmix = CutMix(alpha=config.CUTMIX_ALPHA, prob=config.CUTMIX_PROB)
        self.mixup_cutmix_loss = MixUpCutMixLoss(self.criterion)
        
        # Optimizer
        self.optimizer = self._create_optimizer()
        
        # Scheduler
        self.scheduler = self._create_scheduler()
        
        # Tracking
        self.best_val_acc = 0.0
        self.best_test_acc = 0.0
        self.epochs_without_improvement = 0
        self.current_epoch = 0
        
        # Curriculum learning stages
        self.curriculum_stage = 0
        
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Test samples: {len(self.test_loader.dataset)}")
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer with gradient centralization"""
        # Separate parameters for different learning rates
        backbone_params = []
        attention_params = []
        other_params = []
        
        for name, param in self.model.named_parameters():
            if 'backbone' in name:
                backbone_params.append(param)
            elif 'attention' in name:
                attention_params.append(param)
            else:
                other_params.append(param)
        
        # Use AdamW with different learning rates
        optimizer = optim.AdamW([
            {'params': backbone_params, 'lr': self.config.LEARNING_RATE * 0.1},
            {'params': attention_params, 'lr': self.config.LEARNING_RATE},
            {'params': other_params, 'lr': self.config.LEARNING_RATE}
        ], weight_decay=self.config.WEIGHT_DECAY)
        
        return optimizer
    
    def _create_scheduler(self):
        """Create learning rate scheduler"""
        if self.config.SCHEDULER == 'CosineAnnealingWarmRestarts':
            scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optimizer,
                T_0=self.config.T_0,
                T_mult=self.config.T_MULT,
                eta_min=1e-6
            )
        else:
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.EPOCHS,
                eta_min=1e-6
            )
        
        return scheduler
    
    def _warmup_lr(self, epoch: int):
        """Learning rate warmup"""
        if epoch < self.config.WARMUP_EPOCHS:
            warmup_factor = (epoch + 1) / self.config.WARMUP_EPOCHS
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = param_group['lr'] * warmup_factor
    
    def _apply_gradient_centralization(self):
        """Apply gradient centralization to all parameters"""
        for group in self.optimizer.param_groups:
            for param in group['params']:
                if param.grad is not None:
                    GradientCentralization.centralize_gradient(param.grad)
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch"""
        self.model.train()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config.EPOCHS}')
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Apply MixUp or CutMix randomly
            use_mixup = np.random.rand() < 0.5
            
            if use_mixup:
                images, labels_a, labels_b, lam = self.mixup(images, labels)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.mixup_cutmix_loss(outputs, labels_a, labels_b, lam)
            else:
                images, labels_a, labels_b, lam = self.cutmix(images, labels)
                
                # Forward pass
                outputs = self.model(images)
                loss = self.mixup_cutmix_loss(outputs, labels_a, labels_b, lam)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient centralization
            self._apply_gradient_centralization()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Update EMA
            if self.model_ema is not None:
                self.model_ema.update()
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            
            # For mixed labels, use primary label for accuracy
            if use_mixup or lam < 1.0:
                correct += predicted.eq(labels_a).sum().item()
            else:
                correct += predicted.eq(labels).sum().item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': running_loss / (batch_idx + 1),
                'acc': 100. * correct / total
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return {
            'loss': epoch_loss,
            'accuracy': epoch_acc
        }
    
    @torch.no_grad()
    def validate(self, dataloader: DataLoader, desc: str = 'Validation') -> Dict[str, float]:
        """Validate the model"""
        self.model.eval()
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        
        pbar = tqdm(dataloader, desc=desc)
        
        for images, labels in pbar:
            images, labels = images.to(self.device), labels.to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            pbar.set_postfix({
                'loss': running_loss / (len(all_labels) / dataloader.batch_size),
                'acc': 100. * correct / total
            })
        
        epoch_loss = running_loss / len(dataloader)
        epoch_acc = 100. * correct / total
        
        # Calculate per-class accuracy
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        per_class_acc = {}
        for cls in range(self.config.NUM_CLASSES):
            mask = all_labels == cls
            if mask.sum() > 0:
                cls_acc = (all_preds[mask] == cls).sum() / mask.sum()
                per_class_acc[f'class_{cls}'] = cls_acc * 100
        
        return {
            'loss': epoch_loss,
            'accuracy': epoch_acc,
            'per_class_acc': per_class_acc
        }
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'best_test_acc': self.best_test_acc,
            'config': self.config.__dict__
        }
        
        if self.model_ema is not None:
            checkpoint['ema_state_dict'] = self.model_ema.shadow
        
        # Save latest checkpoint
        checkpoint_path = os.path.join(self.config.SAVE_DIR, 'latest_checkpoint.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best checkpoint
        if is_best:
            best_path = os.path.join(self.config.SAVE_DIR, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"Saved best model with validation accuracy: {self.best_val_acc:.2f}%")
    
    def load_checkpoint(self, checkpoint_path: str):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.current_epoch = checkpoint['epoch']
        self.best_val_acc = checkpoint['best_val_acc']
        self.best_test_acc = checkpoint.get('best_test_acc', 0.0)
        
        if self.model_ema is not None and 'ema_state_dict' in checkpoint:
            self.model_ema.shadow = checkpoint['ema_state_dict']
        
        print(f"Loaded checkpoint from epoch {self.current_epoch}")
    
    def train(self):
        """Complete training loop"""
        print("\n" + "="*50)
        print("Starting Training")
        print("="*50 + "\n")
        
        for epoch in range(self.current_epoch, self.config.EPOCHS):
            self.current_epoch = epoch
            
            # Warmup
            if epoch < self.config.WARMUP_EPOCHS:
                self._warmup_lr(epoch)
            
            # Train
            train_metrics = self.train_epoch(epoch)
            
            # Validate
            val_metrics = self.validate(self.val_loader, desc='Validation')
            
            # Test
            test_metrics = self.validate(self.test_loader, desc='Test')
            
            # Learning rate scheduling
            self.scheduler.step()
            
            # Log metrics
            current_lr = self.optimizer.param_groups[0]['lr']
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)
            self.writer.add_scalar('Train/Loss', train_metrics['loss'], epoch)
            self.writer.add_scalar('Train/Accuracy', train_metrics['accuracy'], epoch)
            self.writer.add_scalar('Val/Loss', val_metrics['loss'], epoch)
            self.writer.add_scalar('Val/Accuracy', val_metrics['accuracy'], epoch)
            self.writer.add_scalar('Test/Loss', test_metrics['loss'], epoch)
            self.writer.add_scalar('Test/Accuracy', test_metrics['accuracy'], epoch)
            
            # Print progress
            print(f"\nEpoch {epoch+1}/{self.config.EPOCHS}")
            print(f"Train - Loss: {train_metrics['loss']:.4f}, Acc: {train_metrics['accuracy']:.2f}%")
            print(f"Val   - Loss: {val_metrics['loss']:.4f}, Acc: {val_metrics['accuracy']:.2f}%")
            print(f"Test  - Loss: {test_metrics['loss']:.4f}, Acc: {test_metrics['accuracy']:.2f}%")
            print(f"LR: {current_lr:.6f}")
            
            # Check for improvement
            is_best = val_metrics['accuracy'] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics['accuracy']
                self.best_test_acc = test_metrics['accuracy']
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1
            
            # Save checkpoint
            if self.config.SAVE_BEST_ONLY:
                if is_best:
                    self.save_checkpoint(epoch, is_best=True)
            else:
                self.save_checkpoint(epoch, is_best=is_best)
            
            # Early stopping
            if self.config.EARLY_STOPPING and self.epochs_without_improvement >= self.config.PATIENCE:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                print(f"Best validation accuracy: {self.best_val_acc:.2f}%")
                print(f"Best test accuracy: {self.best_test_acc:.2f}%")
                break
        
        # Final evaluation with EMA
        if self.model_ema is not None:
            print("\n" + "="*50)
            print("Evaluating with EMA model")
            print("="*50 + "\n")
            
            self.model_ema.apply_shadow()
            final_val_metrics = self.validate(self.val_loader, desc='Final Validation (EMA)')
            final_test_metrics = self.validate(self.test_loader, desc='Final Test (EMA)')
            self.model_ema.restore()
            
            print(f"EMA Val Accuracy: {final_val_metrics['accuracy']:.2f}%")
            print(f"EMA Test Accuracy: {final_test_metrics['accuracy']:.2f}%")
        
        self.writer.close()
        
        print("\n" + "="*50)
        print("Training Complete!")
        print(f"Best Validation Accuracy: {self.best_val_acc:.2f}%")
        print(f"Best Test Accuracy: {self.best_test_acc:.2f}%")
        print("="*50 + "\n")
        
        return self.best_val_acc, self.best_test_acc


if __name__ == "__main__":
    # Load configuration
    config = Config()
    
    # Create trainer
    trainer = Trainer(config)
    
    # Train model
    best_val_acc, best_test_acc = trainer.train()
    
    print(f"\nFinal Results:")
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Best Test Accuracy: {best_test_acc:.2f}%")
