"""
Advanced Loss Functions for IP102 Classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class FocalLoss(nn.Module):
    """Focal Loss for handling class imbalance"""
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

class LabelSmoothingCrossEntropy(nn.Module):
    """Label Smoothing Cross Entropy Loss"""
    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
    
    def forward(self, x, target):
        confidence = 1. - self.smoothing
        logprobs = F.log_softmax(x, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()

class ClassWeightedLoss(nn.Module):
    """Class Weighted Loss for handling imbalanced datasets"""
    def __init__(self, class_weights, base_loss='cross_entropy'):
        super(ClassWeightedLoss, self).__init__()
        self.class_weights = class_weights
        self.base_loss = base_loss
        
        if base_loss == 'cross_entropy':
            self.loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        elif base_loss == 'focal':
            self.loss_fn = FocalLoss()
        else:
            raise ValueError(f"Unknown base loss: {base_loss}")
    
    def forward(self, inputs, targets):
        return self.loss_fn(inputs, targets)

class MixUpLoss(nn.Module):
    """Loss function for MixUp augmentation"""
    def __init__(self, criterion):
        super(MixUpLoss, self).__init__()
        self.criterion = criterion
    
    def forward(self, pred, y_a, y_b, lam):
        return lam * self.criterion(pred, y_a) + (1 - lam) * self.criterion(pred, y_b)

class CutMixLoss(nn.Module):
    """Loss function for CutMix augmentation"""
    def __init__(self, criterion):
        super(CutMixLoss, self).__init__()
        self.criterion = criterion
    
    def forward(self, pred, y_a, y_b, lam):
        return lam * self.criterion(pred, y_a) + (1 - lam) * self.criterion(pred, y_b)

class CombinedLoss(nn.Module):
    """Combined loss function with multiple components"""
    def __init__(self, config, class_weights=None):
        super(CombinedLoss, self).__init__()
        self.config = config
        
        # Base losses
        self.focal_loss = FocalLoss(
            alpha=config.FOCAL_ALPHA,
            gamma=config.FOCAL_GAMMA
        )
        
        self.label_smoothing = LabelSmoothingCrossEntropy(
            smoothing=config.LABEL_SMOOTHING
        )
        
        # Class weighted loss
        if class_weights is not None:
            self.class_weighted = ClassWeightedLoss(
                class_weights=class_weights,
                base_loss='cross_entropy'
            )
        else:
            self.class_weighted = None
        
        # Loss weights
        self.focal_weight = 0.5
        self.smoothing_weight = 0.3
        self.class_weight = 0.2 if class_weights is not None else 0.0
    
    def forward(self, pred, target, mixup_data=None):
        total_loss = 0.0
        loss_dict = {}
        
        if mixup_data is not None:
            # MixUp/CutMix loss
            y_a, y_b, lam = mixup_data
            mixup_loss = lam * self.focal_loss(pred, y_a) + (1 - lam) * self.focal_loss(pred, y_b)
            total_loss += mixup_loss
            loss_dict['mixup_loss'] = mixup_loss.item()
        else:
            # Standard losses
            focal_loss = self.focal_loss(pred, target)
            total_loss += self.focal_weight * focal_loss
            loss_dict['focal_loss'] = focal_loss.item()
            
            smoothing_loss = self.label_smoothing(pred, target)
            total_loss += self.smoothing_weight * smoothing_loss
            loss_dict['smoothing_loss'] = smoothing_loss.item()
            
            if self.class_weighted is not None:
                class_loss = self.class_weighted(pred, target)
                total_loss += self.class_weight * class_loss
                loss_dict['class_loss'] = class_loss.item()
        
        loss_dict['total_loss'] = total_loss.item()
        
        return total_loss, loss_dict

class AccuracyMetrics:
    """Calculate various accuracy metrics"""
    def __init__(self, num_classes):
        self.num_classes = num_classes
        self.reset()
    
    def reset(self):
        self.correct = 0
        self.total = 0
        self.class_correct = [0] * self.num_classes
        self.class_total = [0] * self.num_classes
        self.predictions = []
        self.targets = []
    
    def update(self, pred, target):
        pred_labels = torch.argmax(pred, dim=1)
        
        self.total += target.size(0)
        self.correct += (pred_labels == target).sum().item()
        
        # Per-class accuracy
        for i in range(target.size(0)):
            label = target[i].item()
            self.class_correct[label] += (pred_labels[i] == target[i]).item()
            self.class_total[label] += 1
        
        # Store for detailed metrics
        self.predictions.extend(pred_labels.cpu().numpy())
        self.targets.extend(target.cpu().numpy())
    
    def compute(self):
        accuracy = self.correct / self.total if self.total > 0 else 0
        
        # Per-class accuracy
        class_accuracies = []
        for i in range(self.num_classes):
            if self.class_total[i] > 0:
                class_acc = self.class_correct[i] / self.class_total[i]
                class_accuracies.append(class_acc)
            else:
                class_accuracies.append(0.0)
        
        # Convert to numpy for sklearn metrics
        predictions = np.array(self.predictions)
        targets = np.array(self.targets)
        
        return {
            'accuracy': accuracy,
            'class_accuracies': class_accuracies,
            'predictions': predictions,
            'targets': targets
        }

def calculate_metrics(predictions, targets, num_classes):
    """Calculate comprehensive metrics"""
    from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
    
    # Basic metrics
    accuracy = (predictions == targets).mean()
    
    # Per-class metrics
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, average=None, zero_division=0
    )
    
    # Macro averages
    macro_precision = precision.mean()
    macro_recall = recall.mean()
    macro_f1 = f1.mean()
    
    # Weighted averages
    weighted_precision, weighted_recall, weighted_f1, _ = precision_recall_fscore_support(
        targets, predictions, average='weighted', zero_division=0
    )
    
    # Confusion matrix
    cm = confusion_matrix(targets, predictions)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'macro_precision': macro_precision,
        'macro_recall': macro_recall,
        'macro_f1': macro_f1,
        'weighted_precision': weighted_precision,
        'weighted_recall': weighted_recall,
        'weighted_f1': weighted_f1,
        'confusion_matrix': cm,
        'support': support
    }