"""
Hybrid Pooled MultiHead Attention Model for IP102 Classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from attention import (
    HybridPooledMultiHeadAttention, 
    BackgroundSuppressionModule, 
    AdaptiveFeatureCompletion
)

class MultiScaleFeaturePyramid(nn.Module):
    """Multi-Scale Feature Pyramid with Attention Fusion"""
    def __init__(self, in_channels, scales=[32, 64, 128, 256], attention_fusion='weighted'):
        super(MultiScaleFeaturePyramid, self).__init__()
        self.scales = scales
        self.attention_fusion = attention_fusion
        
        # Feature extraction at different scales
        self.scale_conv = nn.ModuleList()
        for scale in scales:
            self.scale_conv.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, in_channels // 2, 3, padding=1),
                    nn.BatchNorm2d(in_channels // 2),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(in_channels // 2, in_channels // 2, 3, padding=1),
                    nn.BatchNorm2d(in_channels // 2),
                    nn.ReLU(inplace=True)
                )
            )
        
        # Attention for each scale
        self.scale_attention = nn.ModuleList()
        for _ in scales:
            self.scale_attention.append(
                nn.Sequential(
                    nn.Conv2d(in_channels // 2, 1, 1),
                    nn.Sigmoid()
                )
            )
        
        # Fusion layer
        if attention_fusion == 'weighted':
            self.fusion_weights = nn.Parameter(torch.ones(len(scales)) / len(scales))
        elif attention_fusion == 'learned':
            self.fusion_conv = nn.Conv2d(in_channels // 2 * len(scales), in_channels, 1)
        
        self.output_conv = nn.Sequential(
            nn.Conv2d(in_channels // 2, in_channels, 3, padding=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        B, C, H, W = x.shape
        scale_features = []
        
        for i, (scale, conv) in enumerate(zip(self.scales, self.scale_conv)):
            # Resize input to target scale
            if scale != min(H, W):
                target_size = (scale, scale)
                x_resized = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
            else:
                x_resized = x
            
            # Extract features at this scale
            scale_feat = conv(x_resized)
            
            # Apply attention
            attention_weights = self.scale_attention[i](scale_feat)
            attended_feat = scale_feat * attention_weights
            
            # Resize back to original size
            if scale != min(H, W):
                attended_feat = F.interpolate(attended_feat, size=(H, W), mode='bilinear', align_corners=False)
            
            scale_features.append(attended_feat)
        
        # Fuse multi-scale features
        if self.attention_fusion == 'weighted':
            weights = F.softmax(self.fusion_weights, dim=0)
            fused = sum(w * feat for w, feat in zip(weights, scale_features))
        elif self.attention_fusion == 'learned':
            concat_features = torch.cat(scale_features, dim=1)
            fused = self.fusion_conv(concat_features)
        else:  # simple addition
            fused = sum(scale_features)
        
        # Final processing
        output = self.output_conv(fused)
        
        return output

class ResidualAttentionBlock(nn.Module):
    """Residual Attention Block with Skip Connections"""
    def __init__(self, embed_dim, num_heads, dropout=0.1):
        super(ResidualAttentionBlock, self).__init__()
        
        self.attention = HybridPooledMultiHeadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout
        )
        
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # Attention with residual connection
        attn_out, pooled_out = self.attention(self.norm1(x))
        x = x + attn_out
        
        # Feed forward with residual connection
        ff_out = self.feed_forward(self.norm2(x))
        
        # Gating mechanism
        gate_weights = self.gate(x.mean(dim=1))  # Global average pooling
        gated_ff = ff_out * gate_weights.unsqueeze(1)
        
        x = x + gated_ff
        
        return x, pooled_out

class StemCNN(nn.Module):
    """Initial CNN stem for feature extraction"""
    def __init__(self, in_channels=3, out_channels=512):
        super(StemCNN, self).__init__()
        
        self.stem = nn.Sequential(
            # First conv block
            nn.Conv2d(in_channels, 64, 7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(3, stride=2, padding=1),
            
            # Second conv block
            nn.Conv2d(64, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, 3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            
            # Third conv block
            nn.Conv2d(128, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, stride=2),
            
            # Fourth conv block
            nn.Conv2d(256, out_channels, 3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, stride=1, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.stem(x)

class AdaptiveClassificationHead(nn.Module):
    """Adaptive Classification Head with multiple pooling strategies"""
    def __init__(self, embed_dim, num_classes, dropout=0.1):
        super(AdaptiveClassificationHead, self).__init__()
        
        # Multiple pooling strategies
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.attention_pool = nn.Sequential(
            nn.Conv2d(embed_dim, 1, 1),
            nn.Softmax(dim=-1)
        )
        
        # Feature processing
        self.feature_processor = nn.Sequential(
            nn.Linear(embed_dim * 3, embed_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )
        
        # Learnable weights for different pooling strategies
        self.pool_weights = nn.Parameter(torch.ones(3) / 3)
    
    def forward(self, x):
        B, C, H, W = x.shape
        
        # Average pooling
        avg_pooled = self.avg_pool(x).view(B, C)
        
        # Max pooling
        max_pooled = self.max_pool(x).view(B, C)
        
        # Attention pooling
        attention_weights = self.attention_pool(x)  # B, 1, H, W
        attention_pooled = (x * attention_weights).sum(dim=[2, 3])  # B, C
        
        # Weighted combination
        weights = F.softmax(self.pool_weights, dim=0)
        combined_features = (weights[0] * avg_pooled + 
                           weights[1] * max_pooled + 
                           weights[2] * attention_pooled)
        
        # Process features
        processed_features = self.feature_processor(
            torch.cat([avg_pooled, max_pooled, attention_pooled], dim=1)
        )
        
        # Final classification
        logits = self.classifier(processed_features)
        
        return logits

class HybridPooledMultiHeadAttentionModel(nn.Module):
    """Complete Hybrid Pooled MultiHead Attention Model for IP102"""
    def __init__(self, config):
        super(HybridPooledMultiHeadAttentionModel, self).__init__()
        
        self.config = config
        self.embed_dim = config.EMBED_DIM
        self.num_classes = config.NUM_CLASSES
        self.num_heads = config.NUM_HEADS
        self.num_layers = config.NUM_LAYERS
        
        # Stem CNN
        self.stem = StemCNN(in_channels=3, out_channels=self.embed_dim)
        
        # Multi-scale feature pyramid
        self.feature_pyramid = MultiScaleFeaturePyramid(
            in_channels=self.embed_dim,
            scales=config.SCALES,
            attention_fusion=config.ATTENTION_FUSION
        )
        
        # Background suppression
        self.background_suppression = BackgroundSuppressionModule(
            in_channels=self.embed_dim,
            saliency_threshold=config.SALIENCY_THRESHOLD,
            suppression_factor=config.SUPPRESSION_FACTOR
        )
        
        # Adaptive feature completion
        self.feature_completion = AdaptiveFeatureCompletion(
            in_channels=self.embed_dim,
            occlusion_ratio=config.OCCLUSION_RATIO,
            completion_strategy=config.COMPLETION_STRATEGY
        )
        
        # Residual attention blocks
        self.attention_blocks = nn.ModuleList([
            ResidualAttentionBlock(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                dropout=config.DROPOUT
            ) for _ in range(self.num_layers)
        ])
        
        # Classification head
        self.classifier = AdaptiveClassificationHead(
            embed_dim=self.embed_dim,
            num_classes=self.num_classes,
            dropout=config.DROPOUT
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Conv2d):
            torch.nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            if m.bias is not None:
                torch.nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            torch.nn.init.constant_(m.bias, 0)
            torch.nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x):
        B = x.shape[0]
        
        # Stem CNN
        x = self.stem(x)  # B, C, H, W
        
        # Multi-scale feature pyramid
        x = self.feature_pyramid(x)
        
        # Background suppression
        x, saliency_map = self.background_suppression(x)
        
        # Adaptive feature completion
        x, occlusion_map = self.feature_completion(x)
        
        # Convert to sequence format for attention
        B, C, H, W = x.shape
        x_seq = x.permute(0, 2, 3, 1).view(B, H * W, C)  # B, H*W, C
        
        # Apply residual attention blocks
        pooled_outputs = []
        for attention_block in self.attention_blocks:
            x_seq, pooled_out = attention_block(x_seq)
            pooled_outputs.append(pooled_out)
        
        # Convert back to spatial format
        x_spatial = x_seq.view(B, H, W, C).permute(0, 3, 1, 2)  # B, C, H, W
        
        # Classification
        logits = self.classifier(x_spatial)
        
        # Return additional information for analysis
        return {
            'logits': logits,
            'saliency_map': saliency_map,
            'occlusion_map': occlusion_map,
            'pooled_outputs': pooled_outputs
        }
    
    def get_attention_maps(self, x):
        """Extract attention maps for visualization"""
        with torch.no_grad():
            B = x.shape[0]
            
            # Forward pass through stem and feature pyramid
            x = self.stem(x)
            x = self.feature_pyramid(x)
            x, saliency_map = self.background_suppression(x)
            x, occlusion_map = self.feature_completion(x)
            
            # Convert to sequence format
            B, C, H, W = x.shape
            x_seq = x.permute(0, 2, 3, 1).view(B, H * W, C)
            
            # Extract attention from each block
            attention_maps = []
            for attention_block in self.attention_blocks:
                # Get attention weights from the attention module
                attn_module = attention_block.attention
                x_flat = x_seq.view(B, H * W, C)
                
                # Generate Q, K, V
                q = attn_module.q_proj(x_flat).view(B, H * W, attn_module.num_heads, attn_module.head_dim).transpose(1, 2)
                k = attn_module.k_proj(x_flat).view(B, H * W, attn_module.num_heads, attn_module.head_dim).transpose(1, 2)
                
                # Calculate attention weights
                attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(attn_module.head_dim)
                attn_weights = F.softmax(attn_weights, dim=-1)
                
                # Average across heads
                attn_weights = attn_weights.mean(dim=1)  # B, H*W, H*W
                attention_maps.append(attn_weights.view(B, H, W, H, W))
                
                # Update x_seq for next iteration
                x_seq, _ = attention_block(x_seq)
            
            return {
                'attention_maps': attention_maps,
                'saliency_map': saliency_map,
                'occlusion_map': occlusion_map
            }

def create_model(config):
    """Create the model with given configuration"""
    return HybridPooledMultiHeadAttentionModel(config)