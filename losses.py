"""
Advanced Loss Functions for IP102 Training
Includes Focal Loss, Label Smoothing, and combined losses
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    Focuses on hard examples and down-weights easy examples
    
    FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    """
    def __init__(self, 
                 alpha: Optional[torch.Tensor] = None,
                 gamma: float = 2.0,
                 reduction: str = 'mean'):
        """
        Args:
            alpha: Class weights (optional)
            gamma: Focusing parameter (default: 2.0)
            reduction: 'none', 'mean', or 'sum'
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: (N, C) logits
            targets: (N,) class indices
        """
        # Get probabilities
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        
        # Focal term
        focal_term = (1 - p_t) ** self.gamma
        
        # Combine
        loss = focal_term * ce_loss
        
        # Apply class weights if provided
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha[targets]
            loss = alpha_t * loss
        
        # Reduction
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        else:
            return loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label Smoothing Cross Entropy Loss
    Prevents overconfident predictions and improves generalization
    """
    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: (N, C) logits
            targets: (N,) class indices
        """
        log_probs = F.log_softmax(inputs, dim=-1)
        
        # One-hot encoding with smoothing
        num_classes = inputs.size(-1)
        targets_one_hot = torch.zeros_like(inputs)
        targets_one_hot.fill_(self.smoothing / (num_classes - 1))
        targets_one_hot.scatter_(1, targets.unsqueeze(1), self.confidence)
        
        # Compute loss
        loss = (-targets_one_hot * log_probs).sum(dim=-1)
        
        return loss.mean()


class CombinedLoss(nn.Module):
    """
    Combined Loss: Focal Loss + Label Smoothing
    Addresses both class imbalance and overconfidence
    """
    def __init__(self,
                 alpha: Optional[torch.Tensor] = None,
                 gamma: float = 2.0,
                 label_smoothing: float = 0.1,
                 focal_weight: float = 0.7,
                 ls_weight: float = 0.3):
        super().__init__()
        self.focal_loss = FocalLoss(alpha=alpha, gamma=gamma)
        self.ls_loss = LabelSmoothingCrossEntropy(smoothing=label_smoothing)
        self.focal_weight = focal_weight
        self.ls_weight = ls_weight
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        focal = self.focal_loss(inputs, targets)
        ls = self.ls_loss(inputs, targets)
        
        return self.focal_weight * focal + self.ls_weight * ls


class MixUpCutMixLoss(nn.Module):
    """
    Loss function for MixUp and CutMix augmentation
    Handles mixed labels
    """
    def __init__(self, base_loss: nn.Module):
        super().__init__()
        self.base_loss = base_loss
    
    def forward(self, 
                inputs: torch.Tensor,
                targets_a: torch.Tensor,
                targets_b: torch.Tensor,
                lam: float) -> torch.Tensor:
        """
        Args:
            inputs: Model predictions
            targets_a: First set of labels
            targets_b: Second set of labels
            lam: Mixing coefficient
        """
        loss_a = self.base_loss(inputs, targets_a)
        loss_b = self.base_loss(inputs, targets_b)
        
        return lam * loss_a + (1 - lam) * loss_b


def create_loss_function(num_classes: int,
                        class_weights: Optional[torch.Tensor] = None,
                        focal_gamma: float = 2.0,
                        label_smoothing: float = 0.1) -> CombinedLoss:
    """
    Factory function to create the loss function
    """
    # Prepare class weights for focal loss
    if class_weights is not None:
        alpha = class_weights
    else:
        alpha = torch.ones(num_classes)
    
    loss_fn = CombinedLoss(
        alpha=alpha,
        gamma=focal_gamma,
        label_smoothing=label_smoothing,
        focal_weight=0.7,
        ls_weight=0.3
    )
    
    return loss_fn


if __name__ == "__main__":
    # Test loss functions
    print("Testing loss functions...")
    
    # Create dummy data
    batch_size = 8
    num_classes = 3
    inputs = torch.randn(batch_size, num_classes)
    targets = torch.randint(0, num_classes, (batch_size,))
    
    # Test Focal Loss
    focal_loss = FocalLoss(gamma=2.0)
    loss = focal_loss(inputs, targets)
    print(f"Focal Loss: {loss.item():.4f}")
    
    # Test Label Smoothing
    ls_loss = LabelSmoothingCrossEntropy(smoothing=0.1)
    loss = ls_loss(inputs, targets)
    print(f"Label Smoothing Loss: {loss.item():.4f}")
    
    # Test Combined Loss
    combined_loss = CombinedLoss(gamma=2.0, label_smoothing=0.1)
    loss = combined_loss(inputs, targets)
    print(f"Combined Loss: {loss.item():.4f}")
    
    # Test MixUp loss
    mixup_loss = MixUpCutMixLoss(combined_loss)
    targets_b = torch.randint(0, num_classes, (batch_size,))
    loss = mixup_loss(inputs, targets, targets_b, lam=0.7)
    print(f"MixUp Loss: {loss.item():.4f}")
    
    print("\nAll loss functions working correctly!")
