"""
Training Pipeline for IP102 Hybrid Pooled MultiHead Attention Model
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR
import numpy as np
import os
import time
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict

from config import Config
from model import create_model
from dataset import get_dataloaders, MixUp, CutMix
from losses import CombinedLoss, AccuracyMetrics, calculate_metrics

class LionOptimizer(optim.Optimizer):
    """Lion Optimizer implementation"""
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        if not 0.0 <= lr:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 0: {betas[0]}")
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid beta parameter at index 1: {betas[1]}")
        if not 0.0 <= weight_decay:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        
        defaults = dict(lr=lr, betas=betas, weight_decay=weight_decay)
        super(LionOptimizer, self).__init__(params, defaults)
    
    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()
        
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad.data
                if grad.is_sparse:
                    raise RuntimeError('Lion does not support sparse gradients')
                
                state = self.state[p]
                
                # State initialization
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p.data)
                
                exp_avg = state['exp_avg']
                beta1, beta2 = group['betas']
                step = state['step']
                
                # Weight decay
                if group['weight_decay'] != 0:
                    p.data.mul_(1 - group['lr'] * group['weight_decay'])
                
                # Update biased first moment estimate
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                
                # Compute update
                update = exp_avg.sign()
                p.data.add_(update, alpha=-group['lr'])
                
                state['step'] += 1
        
        return loss

class GradientCentralization:
    """Gradient Centralization for better training stability"""
    def __init__(self, model):
        self.model = model
    
    def __call__(self, loss):
        loss.backward()
        
        for name, param in self.model.named_parameters():
            if param.grad is not None and len(param.shape) > 1:
                # Centralize gradients
                param.grad = param.grad - param.grad.mean(dim=tuple(range(1, len(param.shape))), keepdim=True)

class ModelEMA:
    """Exponential Moving Average for model weights"""
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data
    
    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data = self.shadow[name]
    
    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]

class Trainer:
    """Main training class"""
    def __init__(self, config):
        self.config = config
        self.device = config.DEVICE
        
        # Create model
        self.model = create_model(config).to(self.device)
        
        # Create data loaders
        self.train_loader, self.val_loader, self.test_loader, self.class_weights = get_dataloaders(config)
        
        # Loss function
        self.criterion = CombinedLoss(config, self.class_weights)
        
        # Optimizer
        self.optimizer = LionOptimizer(
            self.model.parameters(),
            lr=config.LEARNING_RATE,
            weight_decay=config.WEIGHT_DECAY
        )
        
        # Scheduler
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2,
            eta_min=1e-6
        )
        
        # Gradient centralization
        self.grad_centralization = GradientCentralization(self.model)
        
        # Model EMA
        self.ema = ModelEMA(self.model)
        
        # Augmentation
        self.mixup = MixUp(alpha=config.MIXUP_ALPHA)
        self.cutmix = CutMix(alpha=config.CUTMIX_ALPHA)
        
        # Training history
        self.history = defaultdict(list)
        self.best_val_acc = 0.0
        self.patience_counter = 0
        
        # Create directories
        os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)
        os.makedirs(config.LOG_DIR, exist_ok=True)
    
    def train_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        train_metrics = AccuracyMetrics(self.config.NUM_CLASSES)
        epoch_losses = defaultdict(list)
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch+1}/{self.config.EPOCHS}')
        
        for batch_idx, (data, target) in enumerate(pbar):
            data, target = data.to(self.device), target.to(self.device)
            
            # Apply augmentation
            mixup_data = None
            if np.random.random() < 0.5:  # 50% chance for augmentation
                if np.random.random() < 0.5:
                    # MixUp
                    data, y_a, y_b, lam = self.mixup((data, target))
                    mixup_data = (y_a, y_b, lam)
                else:
                    # CutMix
                    data, y_a, y_b, lam = self.cutmix((data, target))
                    mixup_data = (y_a, y_b, lam)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(data)
            logits = outputs['logits']
            
            # Calculate loss
            loss, loss_dict = self.criterion(logits, target, mixup_data)
            
            # Backward pass with gradient centralization
            self.grad_centralization(loss)
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # Update EMA
            self.ema.update()
            
            # Update metrics
            if mixup_data is None:
                train_metrics.update(logits, target)
            else:
                # For mixup/cutmix, use original target for metrics
                train_metrics.update(logits, target)
            
            # Store losses
            for key, value in loss_dict.items():
                epoch_losses[key].append(value)
            
            # Update progress bar
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{train_metrics.compute()["accuracy"]:.4f}'
            })
        
        # Calculate epoch metrics
        epoch_metrics = train_metrics.compute()
        avg_losses = {key: np.mean(values) for key, values in epoch_losses.items()}
        
        return epoch_metrics, avg_losses
    
    def validate_epoch(self, epoch):
        """Validate for one epoch"""
        self.model.eval()
        val_metrics = AccuracyMetrics(self.config.NUM_CLASSES)
        epoch_losses = defaultdict(list)
        
        with torch.no_grad():
            for data, target in tqdm(self.val_loader, desc='Validation'):
                data, target = data.to(self.device), target.to(self.device)
                
                # Forward pass
                outputs = self.model(data)
                logits = outputs['logits']
                
                # Calculate loss
                loss, loss_dict = self.criterion(logits, target)
                
                # Update metrics
                val_metrics.update(logits, target)
                
                # Store losses
                for key, value in loss_dict.items():
                    epoch_losses[key].append(value)
        
        # Calculate epoch metrics
        epoch_metrics = val_metrics.compute()
        avg_losses = {key: np.mean(values) for key, values in epoch_losses.items()}
        
        return epoch_metrics, avg_losses
    
    def test_epoch(self):
        """Test the model"""
        self.model.eval()
        test_metrics = AccuracyMetrics(self.config.NUM_CLASSES)
        
        # Use EMA weights
        self.ema.apply_shadow()
        
        with torch.no_grad():
            for data, target in tqdm(self.test_loader, desc='Testing'):
                data, target = data.to(self.device), target.to(self.device)
                
                # Forward pass
                outputs = self.model(data)
                logits = outputs['logits']
                
                # Update metrics
                test_metrics.update(logits, target)
        
        # Restore original weights
        self.ema.restore()
        
        # Calculate final metrics
        final_metrics = test_metrics.compute()
        detailed_metrics = calculate_metrics(
            final_metrics['predictions'],
            final_metrics['targets'],
            self.config.NUM_CLASSES
        )
        
        return detailed_metrics
    
    def save_checkpoint(self, epoch, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_acc': self.best_val_acc,
            'history': dict(self.history)
        }
        
        # Save regular checkpoint
        checkpoint_path = os.path.join(self.config.CHECKPOINT_DIR, f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = os.path.join(self.config.CHECKPOINT_DIR, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"New best model saved with validation accuracy: {self.best_val_acc:.4f}")
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_val_acc = checkpoint['best_val_acc']
        self.history = defaultdict(list, checkpoint['history'])
        
        return checkpoint['epoch']
    
    def train(self):
        """Main training loop"""
        print("Starting training...")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")
        print(f"Device: {self.device}")
        
        start_time = time.time()
        
        for epoch in range(self.config.EPOCHS):
            # Training
            train_metrics, train_losses = self.train_epoch(epoch)
            
            # Validation
            val_metrics, val_losses = self.validate_epoch(epoch)
            
            # Update scheduler
            self.scheduler.step()
            
            # Store history
            self.history['train_acc'].append(train_metrics['accuracy'])
            self.history['val_acc'].append(val_metrics['accuracy'])
            for key, value in train_losses.items():
                self.history[f'train_{key}'].append(value)
            for key, value in val_losses.items():
                self.history[f'val_{key}'].append(value)
            
            # Print epoch results
            print(f"Epoch {epoch+1}/{self.config.EPOCHS}:")
            print(f"  Train Acc: {train_metrics['accuracy']:.4f}")
            print(f"  Val Acc: {val_metrics['accuracy']:.4f}")
            print(f"  Val Loss: {val_losses['total_loss']:.4f}")
            print(f"  LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Check for best model
            is_best = val_metrics['accuracy'] > self.best_val_acc
            if is_best:
                self.best_val_acc = val_metrics['accuracy']
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            if (epoch + 1) % 10 == 0 or is_best:
                self.save_checkpoint(epoch, is_best)
            
            # Early stopping
            if self.patience_counter >= self.config.PATIENCE:
                print(f"Early stopping at epoch {epoch+1}")
                break
        
        # Final test
        print("\nRunning final test...")
        test_metrics = self.test_epoch()
        
        # Print final results
        print("\n" + "="*50)
        print("FINAL RESULTS")
        print("="*50)
        print(f"Test Accuracy: {test_metrics['accuracy']:.4f}")
        print(f"Test Precision: {test_metrics['macro_precision']:.4f}")
        print(f"Test Recall: {test_metrics['macro_recall']:.4f}")
        print(f"Test F1-Score: {test_metrics['macro_f1']:.4f}")
        print(f"Training Time: {(time.time() - start_time)/3600:.2f} hours")
        
        # Save final results
        results_path = os.path.join(self.config.RESULTS_DIR, 'final_results.txt')
        with open(results_path, 'w') as f:
            f.write("FINAL RESULTS\n")
            f.write("="*50 + "\n")
            f.write(f"Test Accuracy: {test_metrics['accuracy']:.4f}\n")
            f.write(f"Test Precision: {test_metrics['macro_precision']:.4f}\n")
            f.write(f"Test Recall: {test_metrics['macro_recall']:.4f}\n")
            f.write(f"Test F1-Score: {test_metrics['macro_f1']:.4f}\n")
            f.write(f"Training Time: {(time.time() - start_time)/3600:.2f} hours\n")
        
        return test_metrics

def main():
    """Main training function"""
    config = Config()
    
    # Create trainer
    trainer = Trainer(config)
    
    # Start training
    test_metrics = trainer.train()
    
    return test_metrics

if __name__ == "__main__":
    main()