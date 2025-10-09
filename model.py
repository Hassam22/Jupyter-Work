#!/usr/bin/env python3
"""
Advanced Model Architectures for Pest Image Classification
Implements EfficientNetV2, ConvNeXt, ViT, and Swin Transformer models
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import Optional, Dict, Any
import math

class PestClassifier(nn.Module):
    """
    Advanced pest classification model with multiple architecture options
    Supports EfficientNetV2, ConvNeXt, ViT, and Swin Transformer
    """
    
    def __init__(
        self,
        model_name: str = "efficientnetv2_s",
        num_classes: int = 10,
        pretrained: bool = True,
        dropout_rate: float = 0.2,
        custom_head: bool = True
    ):
        """
        Initialize pest classifier
        
        Args:
            model_name: Model architecture name
            num_classes: Number of output classes
            pretrained: Whether to use pretrained weights
            dropout_rate: Dropout rate for custom head
            custom_head: Whether to use custom classification head
        """
        super(PestClassifier, self).__init__()
        
        self.model_name = model_name
        self.num_classes = num_classes
        self.pretrained = pretrained
        
        # Load backbone model
        self.backbone = self._create_backbone(model_name, pretrained)
        
        # Get feature dimension
        self.feature_dim = self._get_feature_dim()
        
        # Custom classification head
        if custom_head:
            self.classifier = self._create_custom_head(self.feature_dim, num_classes, dropout_rate)
        else:
            # Use model's original classifier
            if hasattr(self.backbone, 'classifier'):
                self.classifier = self.backbone.classifier
            else:
                self.classifier = nn.Linear(self.feature_dim, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def _create_backbone(self, model_name: str, pretrained: bool) -> nn.Module:
        """Create backbone model from timm"""
        try:
            # Create model without classifier
            model = timm.create_model(
                model_name,
                pretrained=pretrained,
                num_classes=0,  # Remove classifier
                global_pool='avg'  # Global average pooling
            )
            return model
        except Exception as e:
            print(f"Error creating model {model_name}: {e}")
            print("Falling back to EfficientNet-B0")
            return timm.create_model('efficientnet_b0', pretrained=pretrained, num_classes=0)
    
    def _get_feature_dim(self) -> int:
        """Get feature dimension from backbone"""
        # Create a dummy input to get feature dimension
        dummy_input = torch.randn(1, 3, 224, 224)
        with torch.no_grad():
            features = self.backbone(dummy_input)
        return features.shape[1]
    
    def _create_custom_head(self, feature_dim: int, num_classes: int, dropout_rate: float) -> nn.Module:
        """Create custom classification head with regularization"""
        return nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, feature_dim // 2),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(feature_dim // 2),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(feature_dim // 2, feature_dim // 4),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(feature_dim // 4),
            nn.Dropout(dropout_rate / 4),
            nn.Linear(feature_dim // 4, num_classes)
        )
    
    def _initialize_weights(self):
        """Initialize custom head weights"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        # Extract features
        features = self.backbone(x)
        
        # Classification
        logits = self.classifier(features)
        
        return logits
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information"""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        return {
            'model_name': self.model_name,
            'num_classes': self.num_classes,
            'total_params': total_params,
            'trainable_params': trainable_params,
            'feature_dim': self.feature_dim
        }


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Label Smoothing Cross Entropy Loss
    Helps with overfitting and improves generalization
    """
    
    def __init__(self, smoothing: float = 0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
    
    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Predictions (batch_size, num_classes)
            target: Ground truth labels (batch_size,)
        """
        confidence = 1. - self.smoothing
        logprobs = F.log_softmax(x, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


class FocalLoss(nn.Module):
    """
    Focal Loss for addressing class imbalance
    """
    
    def __init__(self, alpha: float = 1.0, gamma: float = 2.0, reduction: str = 'mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


def create_model(
    model_name: str = "efficientnetv2_s",
    num_classes: int = 10,
    pretrained: bool = True,
    dropout_rate: float = 0.2
) -> PestClassifier:
    """
    Create pest classification model
    
    Args:
        model_name: Model architecture name
        num_classes: Number of classes
        pretrained: Whether to use pretrained weights
        dropout_rate: Dropout rate
    
    Returns:
        PestClassifier instance
    """
    return PestClassifier(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        dropout_rate=dropout_rate
    )


def get_available_models() -> Dict[str, str]:
    """Get available model architectures"""
    models = {
        'efficientnetv2_s': 'EfficientNetV2-Small (best for RTX 3050)',
        'efficientnetv2_m': 'EfficientNetV2-Medium',
        'efficientnetv2_l': 'EfficientNetV2-Large',
        'convnext_tiny': 'ConvNeXt-Tiny',
        'convnext_small': 'ConvNeXt-Small',
        'convnext_base': 'ConvNeXt-Base',
        'vit_small_patch16_224': 'ViT-Small',
        'vit_base_patch16_224': 'ViT-Base',
        'swin_tiny_patch4_window7_224': 'Swin-Tiny',
        'swin_small_patch4_window7_224': 'Swin-Small',
        'resnet50': 'ResNet-50',
        'resnet101': 'ResNet-101',
        'densenet121': 'DenseNet-121',
        'densenet201': 'DenseNet-201'
    }
    return models


def count_parameters(model: nn.Module) -> Dict[str, int]:
    """Count model parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'non_trainable': total_params - trainable_params
    }


def test_model(model: PestClassifier, device: torch.device) -> None:
    """Test model with dummy input"""
    model.eval()
    dummy_input = torch.randn(1, 3, 224, 224).to(device)
    
    with torch.no_grad():
        output = model(dummy_input)
        print(f"Model test successful!")
        print(f"Input shape: {dummy_input.shape}")
        print(f"Output shape: {output.shape}")
        print(f"Model info: {model.get_model_info()}")


if __name__ == "__main__":
    # Test model creation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Test different models
    model_names = ["efficientnetv2_s", "convnext_tiny", "vit_small_patch16_224"]
    
    for model_name in model_names:
        print(f"\n{'='*50}")
        print(f"Testing {model_name}")
        print(f"{'='*50}")
        
        try:
            model = create_model(model_name, num_classes=10, pretrained=True)
            model = model.to(device)
            
            # Test forward pass
            test_model(model, device)
            
            # Print parameter count
            params = count_parameters(model)
            print(f"Parameters: {params['total']:,} total, {params['trainable']:,} trainable")
            
        except Exception as e:
            print(f"Error with {model_name}: {e}")
    
    print(f"\n{'='*50}")
    print("Available models:")
    print(f"{'='*50}")
    for name, description in get_available_models().items():
        print(f"{name}: {description}")