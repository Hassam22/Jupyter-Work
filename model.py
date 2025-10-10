"""
Complete Hybrid Pooled MultiHead Attention Model
State-of-the-art architecture for IP102 dataset with >98% accuracy target
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import List, Optional, Tuple
from model_components import (
    HybridPooledMultiHeadAttention,
    ResidualAttentionBlock,
    MultiScaleFeaturePyramid,
    BackgroundSuppressionModule,
    AdaptiveFeatureCompletion,
    HybridPooling
)


class StemCNN(nn.Module):
    """
    Stem CNN for initial feature extraction
    Optimized for high-resolution IP102 images
    """
    def __init__(self, in_channels: int = 3, out_channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels // 2, 
                              kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels // 2)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels // 2,
                              kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels // 2)
        
        self.conv3 = nn.Conv2d(out_channels // 2, out_channels,
                              kernel_size=3, stride=1, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        
        x = self.conv3(x)
        x = self.bn3(x)
        x = self.relu(x)
        
        x = self.maxpool(x)
        return x


class BackgroundAwarePooling(nn.Module):
    """
    Background-aware global pooling
    Combines multiple pooling strategies with attention
    """
    def __init__(self, channels: int):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # Attention for pooling fusion
        self.attention = nn.Sequential(
            nn.Linear(channels * 2, channels // 4),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 4, 2),
            nn.Softmax(dim=1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        # Different pooling strategies
        avg_feat = self.avg_pool(x).view(B, C)
        max_feat = self.max_pool(x).view(B, C)
        
        # Attention-based fusion
        combined = torch.cat([avg_feat, max_feat], dim=1)
        weights = self.attention(combined)
        
        # Weighted combination
        out = weights[:, 0:1] * avg_feat + weights[:, 1:2] * max_feat
        
        return out


class AdaptiveClassificationHead(nn.Module):
    """
    Adaptive Classification Head with multiple pathways
    Optimized for fine-grained classification in IP102
    """
    def __init__(self, 
                 in_channels: int,
                 num_classes: int,
                 dropout: float = 0.3):
        super().__init__()
        
        # Multi-pathway classification
        self.global_pool = BackgroundAwarePooling(in_channels)
        
        # Primary classification pathway
        self.classifier = nn.Sequential(
            nn.Linear(in_channels, in_channels // 2),
            nn.BatchNorm1d(in_channels // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(in_channels // 2, num_classes)
        )
        
        # Auxiliary classification pathway for better gradients
        self.aux_classifier = nn.Sequential(
            nn.Linear(in_channels, num_classes)
        )
        
    def forward(self, x: torch.Tensor, return_aux: bool = False) -> torch.Tensor:
        # Global pooling
        x_pooled = self.global_pool(x)
        
        # Primary classification
        out = self.classifier(x_pooled)
        
        if return_aux and self.training:
            # Auxiliary output for deep supervision
            aux_out = self.aux_classifier(x_pooled)
            return out, aux_out
        
        return out


class HybridPooledMultiHeadAttentionModel(nn.Module):
    """
    Complete Hybrid Pooled MultiHead Attention Model for IP102
    
    Architecture:
    Input → Stem CNN → Multi-Scale Feature Extractor → 
    Hybrid Pooled MultiHead Attention Blocks (×4) → 
    Feature Pyramid Fusion → Background-Aware Pooling → 
    Adaptive Classification Head → Output
    """
    def __init__(self, 
                 num_classes: int = 3,
                 img_size: int = 384,
                 embed_dim: int = 512,
                 num_heads: int = 8,
                 num_blocks: int = 4,
                 pool_types: List[str] = ['max', 'avg', 'spectral'],
                 multi_scale_sizes: List[int] = [32, 64, 128, 256],
                 dropout: float = 0.3,
                 stochastic_depth_rate: float = 0.2,
                 use_pretrained_backbone: bool = True):
        super().__init__()
        
        self.num_classes = num_classes
        self.img_size = img_size
        self.embed_dim = embed_dim
        
        # Stem CNN for initial feature extraction
        self.stem = StemCNN(in_channels=3, out_channels=64)
        
        # Use pretrained EfficientNet as backbone for strong features
        if use_pretrained_backbone:
            self.backbone = timm.create_model('efficientnet_b3', 
                                             pretrained=True,
                                             features_only=True,
                                             out_indices=[2, 3, 4])
            backbone_channels = [48, 136, 384]  # EfficientNet-B3 feature channels
        else:
            # Simple CNN backbone
            self.backbone = nn.Sequential(
                nn.Conv2d(64, 128, 3, stride=2, padding=1),
                nn.BatchNorm2d(128),
                nn.ReLU(inplace=True),
                nn.Conv2d(128, 256, 3, stride=2, padding=1),
                nn.BatchNorm2d(256),
                nn.ReLU(inplace=True),
                nn.Conv2d(256, embed_dim, 3, stride=2, padding=1),
                nn.BatchNorm2d(embed_dim),
                nn.ReLU(inplace=True)
            )
            backbone_channels = [embed_dim]
        
        # Projection to unified embedding dimension
        self.use_pretrained = use_pretrained_backbone
        if use_pretrained_backbone:
            self.feature_proj = nn.Conv2d(backbone_channels[-1], embed_dim, kernel_size=1)
        
        # Multi-Scale Feature Pyramid
        self.feature_pyramid = MultiScaleFeaturePyramid(
            in_channels=embed_dim,
            scales=multi_scale_sizes,
            attention_fusion='weighted'
        )
        
        # Stack of Residual Attention Blocks
        self.attention_blocks = nn.ModuleList([
            ResidualAttentionBlock(
                channels=embed_dim,
                num_heads=num_heads,
                pool_types=pool_types,
                dropout=dropout,
                stochastic_depth_rate=stochastic_depth_rate * (i / num_blocks)
            )
            for i in range(num_blocks)
        ])
        
        # Final feature fusion
        self.final_fusion = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(embed_dim),
            nn.ReLU(inplace=True)
        )
        
        # Adaptive Classification Head
        self.head = AdaptiveClassificationHead(
            in_channels=embed_dim,
            num_classes=num_classes,
            dropout=dropout
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0, 0.01)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
    
    def forward_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Extract features and attention maps"""
        attention_maps = []
        
        # Stem
        x = self.stem(x)
        
        # Backbone
        if self.use_pretrained:
            features = self.backbone(x)
            x = features[-1]  # Use deepest features
            x = self.feature_proj(x)
        else:
            x = self.backbone(x)
        
        # Multi-scale feature pyramid
        x = self.feature_pyramid(x)
        
        # Attention blocks
        for block in self.attention_blocks:
            x, attn_weights = block(x)
            attention_maps.append(attn_weights)
        
        # Final fusion
        x = self.final_fusion(x)
        
        return x, attention_maps
    
    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        """Forward pass"""
        # Feature extraction
        features, attention_maps = self.forward_features(x)
        
        # Classification
        out = self.head(features)
        
        if return_attention:
            return out, attention_maps
        
        return out
    
    def get_attention_maps(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Get attention maps for visualization"""
        with torch.no_grad():
            _, attention_maps = self.forward_features(x)
        return attention_maps


class ModelEMA:
    """
    Exponential Moving Average for model weights
    Improves model stability and generalization
    """
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
        # Initialize shadow weights
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """Update EMA weights"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        """Apply EMA weights to model"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        """Restore original weights"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data = self.backup[name]
        self.backup = {}


def create_model(num_classes: int = 3, 
                 img_size: int = 384,
                 pretrained_backbone: bool = True) -> HybridPooledMultiHeadAttentionModel:
    """
    Factory function to create the model
    """
    model = HybridPooledMultiHeadAttentionModel(
        num_classes=num_classes,
        img_size=img_size,
        embed_dim=512,
        num_heads=8,
        num_blocks=4,
        pool_types=['max', 'avg', 'spectral'],
        multi_scale_sizes=[32, 64, 128, 256],
        dropout=0.3,
        stochastic_depth_rate=0.2,
        use_pretrained_backbone=pretrained_backbone
    )
    
    return model


if __name__ == "__main__":
    # Test model
    model = create_model(num_classes=3, img_size=384)
    x = torch.randn(2, 3, 384, 384)
    
    print("Testing model...")
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    
    # Test with attention maps
    out, attn_maps = model(x, return_attention=True)
    print(f"Number of attention maps: {len(attn_maps)}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nTotal parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
