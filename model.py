"""
Model Architecture Module for IP102 Pest Classification

Implements state-of-the-art architectures:
- EfficientNetV2 (Primary choice - best accuracy/efficiency trade-off)
- ConvNeXt (Alternative high-performance option)
"""

import torch
import torch.nn as nn
import timm


class PestClassifier(nn.Module):
    """
    Pest Classification Model using Pre-trained Backbones
    
    Args:
        num_classes: Number of output classes
        model_name: Name of the backbone architecture
        pretrained: Whether to use ImageNet pre-trained weights
        dropout_rate: Dropout probability for regularization
    """
    
    def __init__(
        self, 
        num_classes: int = 10,
        model_name: str = 'tf_efficientnetv2_s',
        pretrained: bool = True,
        dropout_rate: float = 0.3
    ):
        super(PestClassifier, self).__init__()
        
        self.num_classes = num_classes
        self.model_name = model_name
        
        # Create backbone using timm (PyTorch Image Models)
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,  # Remove classification head
            drop_rate=dropout_rate,
            drop_path_rate=0.2  # Stochastic depth for better regularization
        )
        
        # Get feature dimension
        self.feature_dim = self.backbone.num_features
        
        # Custom classification head with additional regularization
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.feature_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(512, num_classes)
        )
        
        # Initialize classifier weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize the classification head with proper initialization"""
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, 3, H, W)
        
        Returns:
            Logits of shape (batch_size, num_classes)
        """
        features = self.backbone(x)
        output = self.classifier(features)
        return output
    
    def get_feature_extractor(self):
        """Return the backbone for feature extraction"""
        return self.backbone


def create_model(
    num_classes: int = 10,
    model_name: str = 'tf_efficientnetv2_s',
    pretrained: bool = True,
    device: str = 'cuda'
) -> PestClassifier:
    """
    Factory function to create and configure the model
    
    Args:
        num_classes: Number of output classes
        model_name: Backbone architecture name
        pretrained: Use ImageNet pre-trained weights
        device: Device to load model on
    
    Returns:
        Configured PestClassifier model
    """
    
    model = PestClassifier(
        num_classes=num_classes,
        model_name=model_name,
        pretrained=pretrained,
        dropout_rate=0.3
    )
    
    model = model.to(device)
    
    print(f"\n{'='*60}")
    print(f"Model Architecture: {model_name}")
    print(f"Number of Classes: {num_classes}")
    print(f"Pre-trained: {pretrained}")
    print(f"Feature Dimension: {model.feature_dim}")
    print(f"Total Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"{'='*60}\n")
    
    return model


def get_recommended_models():
    """
    Return a list of recommended model architectures for fine-grained classification
    
    Ranked by expected performance on pest classification:
    1. EfficientNetV2-S: Best balance of accuracy and speed
    2. ConvNeXt-Tiny: Excellent for fine-grained tasks
    3. EfficientNetV2-M: Higher capacity, may overfit on small datasets
    4. Swin-Tiny: Good but slower than EfficientNet
    """
    return {
        'tf_efficientnetv2_s': {
            'description': 'EfficientNetV2-Small - Best overall choice',
            'input_size': 384,
            'params': '21M',
            'speed': 'Fast',
            'accuracy': 'Very High'
        },
        'convnext_tiny': {
            'description': 'ConvNeXt-Tiny - Excellent for fine-grained tasks',
            'input_size': 224,
            'params': '28M',
            'speed': 'Fast',
            'accuracy': 'Very High'
        },
        'tf_efficientnetv2_m': {
            'description': 'EfficientNetV2-Medium - Higher capacity',
            'input_size': 480,
            'params': '54M',
            'speed': 'Medium',
            'accuracy': 'Highest'
        },
        'swin_tiny_patch4_window7_224': {
            'description': 'Swin Transformer Tiny - Attention-based',
            'input_size': 224,
            'params': '28M',
            'speed': 'Medium',
            'accuracy': 'Very High'
        }
    }


if __name__ == "__main__":
    # Test model creation
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Test EfficientNetV2
    model = create_model(
        num_classes=10,
        model_name='tf_efficientnetv2_s',
        pretrained=True,
        device=device
    )
    
    # Test forward pass
    dummy_input = torch.randn(2, 3, 224, 224).to(device)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output logits range: [{output.min().item():.3f}, {output.max().item():.3f}]")
    
    # Print recommended models
    print("\n" + "="*60)
    print("RECOMMENDED MODEL ARCHITECTURES:")
    print("="*60)
    for name, info in get_recommended_models().items():
        print(f"\n{name}:")
        for key, value in info.items():
            print(f"  {key}: {value}")
