"""
Advanced Attention Mechanisms for IP102 Classification
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from einops import rearrange, repeat

class ChannelAttention(nn.Module):
    """Channel Attention Module"""
    def __init__(self, in_channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_channels // reduction, in_channels, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)

class SpatialAttention(nn.Module):
    """Spatial Attention Module"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv(x)
        return self.sigmoid(x)

class MultiScaleAttention(nn.Module):
    """Multi-Scale Attention Module"""
    def __init__(self, in_channels, scales=[1, 2, 4, 8]):
        super(MultiScaleAttention, self).__init__()
        self.scales = scales
        self.convs = nn.ModuleList()
        
        for scale in scales:
            self.convs.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, in_channels // 4, 1),
                    nn.BatchNorm2d(in_channels // 4),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(in_channels // 4, in_channels // 4, 3, 
                             padding=scale, dilation=scale),
                    nn.BatchNorm2d(in_channels // 4),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(in_channels // 4, in_channels, 1)
                )
            )
        
        self.fusion = nn.Conv2d(in_channels * len(scales), in_channels, 1)
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 16, 1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 16, 1, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        scale_features = []
        for conv in self.convs:
            scale_features.append(conv(x))
        
        # Concatenate multi-scale features
        multi_scale = torch.cat(scale_features, dim=1)
        fused = self.fusion(multi_scale)
        
        # Generate attention weights
        attention_weights = self.attention(fused)
        
        return fused * attention_weights

class SpectralPooling(nn.Module):
    """Spectral Pooling for frequency domain attention"""
    def __init__(self, pool_size=2):
        super(SpectralPooling, self).__init__()
        self.pool_size = pool_size
    
    def forward(self, x):
        # Apply FFT
        fft = torch.fft.fft2(x, dim=(-2, -1))
        
        # Keep only low frequencies
        h, w = fft.shape[-2:]
        fft_cropped = fft[..., :h//self.pool_size, :w//self.pool_size]
        
        # Apply inverse FFT
        x_pooled = torch.fft.ifft2(fft_cropped, dim=(-2, -1)).real
        
        return x_pooled

class HybridPooling(nn.Module):
    """Hybrid Pooling combining Max, Average, and Spectral pooling"""
    def __init__(self, pool_types=['max', 'avg', 'spectral']):
        super(HybridPooling, self).__init__()
        self.pool_types = pool_types
        self.spectral_pool = SpectralPooling()
        
        # Learnable weights for different pooling types
        self.pool_weights = nn.Parameter(torch.ones(len(pool_types)) / len(pool_types))
    
    def forward(self, x):
        pooled_features = []
        
        if 'max' in self.pool_types:
            max_pooled = F.adaptive_avg_pool2d(x, (1, 1))  # Using adaptive for consistency
            pooled_features.append(max_pooled)
        
        if 'avg' in self.pool_types:
            avg_pooled = F.adaptive_avg_pool2d(x, (1, 1))
            pooled_features.append(avg_pooled)
        
        if 'spectral' in self.pool_types:
            spectral_pooled = self.spectral_pool(x)
            spectral_pooled = F.adaptive_avg_pool2d(spectral_pooled, (1, 1))
            pooled_features.append(spectral_pooled)
        
        # Weighted combination
        weights = F.softmax(self.pool_weights, dim=0)
        combined = sum(w * feat for w, feat in zip(weights, pooled_features))
        
        return combined

class HybridPooledMultiHeadAttention(nn.Module):
    """Main Hybrid Pooled MultiHead Attention Module"""
    def __init__(self, embed_dim, num_heads, pool_types=['max', 'avg', 'spectral'], 
                 attention_fusion='adaptive', dropout=0.1):
        super(HybridPooledMultiHeadAttention, self).__init__()
        
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.attention_fusion = attention_fusion
        
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        
        # Multi-head attention components
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        
        # Attention mechanisms
        self.channel_attention = ChannelAttention(embed_dim)
        self.spatial_attention = SpatialAttention()
        self.multiscale_attention = MultiScaleAttention(embed_dim)
        
        # Hybrid pooling
        self.hybrid_pooling = HybridPooling(pool_types)
        
        # Fusion mechanisms
        if attention_fusion == 'adaptive':
            self.fusion_weights = nn.Parameter(torch.ones(4) / 4)  # 4 attention types
        elif attention_fusion == 'learned':
            self.fusion_conv = nn.Conv2d(embed_dim * 4, embed_dim, 1)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(embed_dim)
        
    def forward(self, x):
        if len(x.shape) == 3:  # Sequence format (B, H*W, C)
            B, HW, C = x.shape
            H = W = int(HW ** 0.5)
            x_flat = x
        else:  # Spatial format (B, H, W, C)
            B, H, W, C = x.shape
            x_flat = x.view(B, H * W, C)
        
        # Generate Q, K, V
        q = self.q_proj(x_flat).view(B, H * W, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x_flat).view(B, H * W, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x_flat).view(B, H * W, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Standard multi-head attention
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, H * W, C)
        
        # Reshape for 2D attention mechanisms
        if len(x.shape) == 3:  # Sequence format
            x_2d = x.view(B, H, W, C).permute(0, 3, 1, 2)  # B, C, H, W
        else:  # Spatial format
            x_2d = x.permute(0, 3, 1, 2)  # B, C, H, W
        
        # Channel attention
        channel_attn = self.channel_attention(x_2d)
        channel_output = x_2d * channel_attn
        
        # Spatial attention
        spatial_attn = self.spatial_attention(x_2d)
        spatial_output = x_2d * spatial_attn
        
        # Multi-scale attention
        multiscale_output = self.multiscale_attention(x_2d)
        
        # Reshape back to sequence format
        channel_output = channel_output.permute(0, 2, 3, 1).view(B, H * W, C)
        spatial_output = spatial_output.permute(0, 2, 3, 1).view(B, H * W, C)
        multiscale_output = multiscale_output.permute(0, 2, 3, 1).view(B, H * W, C)
        
        # Fuse different attention outputs
        if self.attention_fusion == 'adaptive':
            weights = F.softmax(self.fusion_weights, dim=0)
            fused_output = (weights[0] * attn_output + 
                          weights[1] * channel_output + 
                          weights[2] * spatial_output + 
                          weights[3] * multiscale_output)
        elif self.attention_fusion == 'learned':
            # Concatenate and learn fusion
            concat_output = torch.cat([attn_output, channel_output, 
                                     spatial_output, multiscale_output], dim=-1)
            concat_2d = concat_output.view(B, H, W, -1).permute(0, 3, 1, 2)
            fused_2d = self.fusion_conv(concat_2d)
            fused_output = fused_2d.permute(0, 2, 3, 1).view(B, H * W, C)
        else:  # simple addition
            fused_output = attn_output + channel_output + spatial_output + multiscale_output
        
        # Apply hybrid pooling
        pooled_output = self.hybrid_pooling(fused_output.view(B, H, W, C).permute(0, 3, 1, 2))
        pooled_output = pooled_output.view(B, C)
        
        # Final projection and normalization
        output = self.out_proj(fused_output)
        output = self.dropout(output)
        output = self.layer_norm(output + x_flat)
        
        return output, pooled_output

class BackgroundSuppressionModule(nn.Module):
    """Background Suppression Module for noise reduction"""
    def __init__(self, in_channels, saliency_threshold=0.7, suppression_factor=0.3):
        super(BackgroundSuppressionModule, self).__init__()
        self.saliency_threshold = saliency_threshold
        self.suppression_factor = suppression_factor
        
        # Saliency detection
        self.saliency_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, 1, 1),
            nn.Sigmoid()
        )
        
        # Background suppression
        self.suppression_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 2, in_channels, 1)
        )
    
    def forward(self, x):
        # Generate saliency map
        saliency = self.saliency_conv(x)
        
        # Create suppression mask
        suppression_mask = torch.where(
            saliency > self.saliency_threshold,
            torch.ones_like(saliency),
            torch.ones_like(saliency) * self.suppression_factor
        )
        
        # Apply suppression
        suppressed_features = self.suppression_conv(x)
        output = x * suppression_mask + suppressed_features * (1 - suppression_mask)
        
        return output, saliency

class AdaptiveFeatureCompletion(nn.Module):
    """Adaptive Feature Completion for occlusion robustness"""
    def __init__(self, in_channels, occlusion_ratio=0.2, completion_strategy='attention'):
        super(AdaptiveFeatureCompletion, self).__init__()
        self.occlusion_ratio = occlusion_ratio
        self.completion_strategy = completion_strategy
        
        # Occlusion detection
        self.occlusion_detector = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // 4, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels // 4, 1, 1),
            nn.Sigmoid()
        )
        
        # Feature completion network
        self.completion_net = nn.Sequential(
            nn.Conv2d(in_channels, in_channels * 2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels * 2, in_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels, in_channels, 1)
        )
        
        if completion_strategy == 'attention':
            self.attention_completion = nn.MultiheadAttention(in_channels, num_heads=8)
    
    def forward(self, x):
        # Detect occluded regions
        occlusion_mask = self.occlusion_detector(x)
        
        # Create random occlusion for training
        if self.training:
            B, C, H, W = x.shape
            num_occluded = int(H * W * self.occlusion_ratio)
            
            # Random occlusion
            flat_indices = torch.randperm(H * W)[:num_occluded]
            occluded_mask = torch.zeros(H * W, device=x.device)
            occluded_mask[flat_indices] = 1
            occluded_mask = occluded_mask.view(H, W).unsqueeze(0).unsqueeze(0)
        else:
            occluded_mask = (occlusion_mask < 0.5).float()
        
        # Complete features
        if self.completion_strategy == 'attention':
            # Use attention for completion
            x_flat = x.view(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
            completed_flat, _ = self.attention_completion(x_flat, x_flat, x_flat)
            completed = completed_flat.permute(0, 2, 1).view(x.shape)
        else:
            # Use CNN for completion
            completed = self.completion_net(x)
        
        # Blend original and completed features
        output = x * (1 - occluded_mask) + completed * occluded_mask
        
        return output, occlusion_mask