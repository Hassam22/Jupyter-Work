"""
State-of-the-Art Model Architectures for Pest Classification
Implements EfficientNetV2, ConvNeXt, and Vision Transformer models with pretrained weights.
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
    """
    
    def __init__(
        self,
        num_classes: int = 10,
        model_name: str = 'efficientnetv2_rw_s',
        pretrained: bool = True,
        dropout_rate: float = 0.2,
        drop_path_rate: float = 0.1
    ):
        """
        Initialize the pest classification model
        
        Args:
            num_classes: Number of output classes
            model_name: Model architecture name (from timm library)
            pretrained: Whether to use pretrained weights
            dropout_rate: Dropout rate for regularization
            drop_path_rate: Drop path rate for regularization
        """
        super(PestClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.model_name = model_name
        
        # Create the backbone model
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove the classifier head
            drop_rate=dropout_rate,
            drop_path_rate=drop_path_rate
        )
        
        # Get the number of features from the backbone
        self.num_features = self.backbone.num_features
        
        # Create custom classifier head
        self.classifier = self._create_classifier_head()
        
        # Initialize weights
        self._initialize_weights()
    
    def _create_classifier_head(self) -> nn.Module:
        """Create an advanced classifier head with regularization"""
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(self.num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(256, self.num_classes)
        )
    
    def _initialize_weights(self):
        """Initialize classifier weights"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass"""
        # Extract features from backbone
        features = self.backbone(x)
        
        # Apply classifier
        output = self.classifier(features)
        
        return output
    
    def get_feature_maps(self, x: torch.Tensor) -> torch.Tensor:
        """Extract feature maps for visualization"""
        return self.backbone(x)

class EfficientNetV2Classifier(PestClassifier):
    """EfficientNetV2-based classifier optimized for pest classification"""
    
    def __init__(self, num_classes: int = 10, variant: str = 's'):
        """
        Initialize EfficientNetV2 classifier
        
        Args:
            num_classes: Number of output classes
            variant: EfficientNetV2 variant ('s', 'm', 'l')
        """
        model_name = f'efficientnetv2_rw_{variant}'
        super().__init__(
            num_classes=num_classes,
            model_name=model_name,
            pretrained=True,
            dropout_rate=0.2,
            drop_path_rate=0.1
        )

class ConvNeXtClassifier(PestClassifier):
    """ConvNeXt-based classifier for pest classification"""
    
    def __init__(self, num_classes: int = 10, variant: str = 'tiny'):
        """
        Initialize ConvNeXt classifier
        
        Args:
            num_classes: Number of output classes
            variant: ConvNeXt variant ('tiny', 'small', 'base')
        """
        model_name = f'convnext_{variant}'
        super().__init__(
            num_classes=num_classes,
            model_name=model_name,
            pretrained=True,
            dropout_rate=0.1,
            drop_path_rate=0.1
        )

class SwinTransformerClassifier(PestClassifier):
    """Swin Transformer-based classifier for pest classification"""
    
    def __init__(self, num_classes: int = 10, variant: str = 'tiny_patch4_window7_224'):
        """
        Initialize Swin Transformer classifier
        
        Args:
            num_classes: Number of output classes
            variant: Swin Transformer variant
        """
        model_name = f'swin_{variant}'
        super().__init__(
            num_classes=num_classes,
            model_name=model_name,
            pretrained=True,
            dropout_rate=0.1,
            drop_path_rate=0.1
        )

class EnsembleClassifier(nn.Module):
    """Ensemble of multiple models for improved accuracy"""
    
    def __init__(self, models: list, weights: Optional[list] = None):
        """
        Initialize ensemble classifier
        
        Args:
            models: List of trained models
            weights: Optional weights for each model
        """
        super(EnsembleClassifier, self).__init__()
        
        self.models = nn.ModuleList(models)
        self.weights = weights if weights else [1.0] * len(models)
        self.weights = torch.tensor(self.weights) / sum(self.weights)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through ensemble"""
        outputs = []
        
        for model in self.models:
            with torch.no_grad():
                output = F.softmax(model(x), dim=1)
                outputs.append(output)
        
        # Weighted average
        ensemble_output = torch.zeros_like(outputs[0])
        for i, output in enumerate(outputs):
            ensemble_output += self.weights[i] * output
        
        return torch.log(ensemble_output + 1e-8)  # Convert back to log probabilities

def create_model(
    model_type: str = 'efficientnetv2',
    num_classes: int = 10,
    pretrained: bool = True,
    **kwargs
) -> nn.Module:
    """
    Factory function to create different model architectures
    
    Args:
        model_type: Type of model ('efficientnetv2', 'convnext', 'swin')
        num_classes: Number of output classes
        pretrained: Whether to use pretrained weights
        **kwargs: Additional arguments for model creation
    
    Returns:
        Initialized model
    """
    
    if model_type.lower() == 'efficientnetv2':
        variant = kwargs.get('variant', 's')
        return EfficientNetV2Classifier(num_classes=num_classes, variant=variant)
    
    elif model_type.lower() == 'convnext':
        variant = kwargs.get('variant', 'tiny')
        return ConvNeXtClassifier(num_classes=num_classes, variant=variant)
    
    elif model_type.lower() == 'swin':
        variant = kwargs.get('variant', 'tiny_patch4_window7_224')
        return SwinTransformerClassifier(num_classes=num_classes, variant=variant)
    
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

def get_model_info(model: nn.Module) -> Dict[str, Any]:
    """Get information about the model"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'model_size_mb': total_params * 4 / (1024 * 1024),  # Assuming float32
        'architecture': model.__class__.__name__
    }

def load_pretrained_weights(model: nn.Module, checkpoint_path: str, strict: bool = True) -> nn.Module:
    """Load pretrained weights from checkpoint"""
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        model.load_state_dict(state_dict, strict=strict)
        print(f"✓ Loaded pretrained weights from {checkpoint_path}")
        
    except Exception as e:
        print(f"✗ Failed to load pretrained weights: {e}")
        
    return model

# Model configurations optimized for RTX 3050
MODEL_CONFIGS = {
    'efficientnetv2_s': {
        'model_type': 'efficientnetv2',
        'variant': 's',
        'batch_size': 32,
        'image_size': 224,
        'memory_efficient': True
    },
    'convnext_tiny': {
        'model_type': 'convnext',
        'variant': 'tiny',
        'batch_size': 24,
        'image_size': 224,
        'memory_efficient': True
    },
    'swin_tiny': {
        'model_type': 'swin',
        'variant': 'tiny_patch4_window7_224',
        'batch_size': 20,
        'image_size': 224,
        'memory_efficient': False
    }
}

if __name__ == "__main__":
    # Test model creation
    print("Testing model architectures...")
    
    for config_name, config in MODEL_CONFIGS.items():
        print(f"\n{config_name.upper()}:")
        try:
            model = create_model(
                model_type=config['model_type'],
                num_classes=10,
                variant=config.get('variant', 's')
            )
            
            info = get_model_info(model)
            print(f"  Parameters: {info['total_parameters']:,}")
            print(f"  Model size: {info['model_size_mb']:.1f} MB")
            print(f"  Recommended batch size: {config['batch_size']}")
            
            # Test forward pass
            x = torch.randn(1, 3, config['image_size'], config['image_size'])
            with torch.no_grad():
                output = model(x)
            print(f"  Output shape: {output.shape}")
            print("  ✓ Model creation successful")
            
        except Exception as e:
            print(f"  ✗ Model creation failed: {e}")
    
    print("\n✓ Model testing complete!")