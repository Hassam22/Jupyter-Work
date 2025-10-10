"""
Advanced Model Components for Hybrid Pooled MultiHead Attention
Implements state-of-the-art attention mechanisms for IP102 dataset
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import List, Optional, Tuple


class SpectralPooling(nn.Module):
    """Spectral Pooling in frequency domain for better feature preservation"""
    def __init__(self, pool_size: int = 2):
        super().__init__()
        self.pool_size = pool_size
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        # FFT transform
        x_freq = torch.fft.rfft2(x, dim=(-2, -1))
        
        # Crop in frequency domain
        h_crop = H // self.pool_size
        w_crop = W // (self.pool_size * 2) + 1
        
        x_freq_crop = x_freq[:, :, :h_crop, :w_crop]
        
        # Inverse FFT
        x_pooled = torch.fft.irfft2(x_freq_crop, s=(h_crop, h_crop))
        return x_pooled


class HybridPooling(nn.Module):
    """
    Hybrid Pooling combining Max, Average, and Spectral pooling
    with learnable fusion weights
    """
    def __init__(self, pool_types: List[str] = ['max', 'avg', 'spectral']):
        super().__init__()
        self.pool_types = pool_types
        self.num_pools = len(pool_types)
        
        # Learnable fusion weights
        self.fusion_weights = nn.Parameter(torch.ones(self.num_pools) / self.num_pools)
        
        if 'spectral' in pool_types:
            self.spectral_pool = SpectralPooling()
    
    def forward(self, x: torch.Tensor, pool_size: int = 2) -> torch.Tensor:
        pooled_features = []
        
        for pool_type in self.pool_types:
            if pool_type == 'max':
                pooled = F.max_pool2d(x, kernel_size=pool_size)
            elif pool_type == 'avg':
                pooled = F.avg_pool2d(x, kernel_size=pool_size)
            elif pool_type == 'spectral':
                pooled = self.spectral_pool(x)
            else:
                raise ValueError(f"Unknown pool type: {pool_type}")
            
            pooled_features.append(pooled)
        
        # Weighted fusion with softmax normalized weights
        weights = F.softmax(self.fusion_weights, dim=0)
        fused = sum(w * f for w, f in zip(weights, pooled_features))
        
        return fused


class ChannelAttention(nn.Module):
    """
    Channel Attention Module with squeeze-and-excitation
    Enhanced with multi-scale global context
    """
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        
        # Both average and max pooling
        avg_out = self.fc(self.avg_pool(x).view(B, C))
        max_out = self.fc(self.max_pool(x).view(B, C))
        
        # Combine and apply sigmoid
        out = self.sigmoid(avg_out + max_out).view(B, C, 1, 1)
        return x * out.expand_as(x)


class SpatialAttention(nn.Module):
    """
    Spatial Attention Module
    Focuses on 'where' is important in the feature map
    """
    def __init__(self, kernel_size: int = 7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, 
                             padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel-wise max and average
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        
        # Concatenate and apply convolution
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.sigmoid(self.conv(out))
        
        return x * out


class MultiScaleAttention(nn.Module):
    """
    Multi-Scale Attention for handling scale variation in IP102
    Applies attention at different spatial scales
    """
    def __init__(self, channels: int, scales: List[int] = [1, 2, 4]):
        super().__init__()
        self.scales = scales
        self.convs = nn.ModuleList([
            nn.Conv2d(channels, channels, kernel_size=3, 
                     padding=scale, dilation=scale)
            for scale in scales
        ])
        self.fusion = nn.Conv2d(channels * len(scales), channels, kernel_size=1)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = []
        for conv in self.convs:
            features.append(conv(x))
        
        # Concatenate multi-scale features
        fused = torch.cat(features, dim=1)
        fused = self.fusion(fused)
        fused = self.bn(fused)
        fused = self.relu(fused)
        
        return fused + x  # Residual connection


class HybridPooledMultiHeadAttention(nn.Module):
    """
    Hybrid Pooled Multi-Head Attention
    Core innovation combining multiple attention mechanisms with hybrid pooling
    """
    def __init__(self, 
                 embed_dim: int, 
                 num_heads: int = 8,
                 pool_types: List[str] = ['max', 'avg', 'spectral'],
                 dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"
        
        self.scale = self.head_dim ** -0.5
        
        # Q, K, V projections
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
        # Hybrid pooling for keys and values
        self.hybrid_pool = HybridPooling(pool_types)
        
        # Channel and Spatial attention
        self.channel_attn = ChannelAttention(embed_dim)
        self.spatial_attn = SpatialAttention()
        self.multiscale_attn = MultiScaleAttention(embed_dim)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C, H, W = x.shape
        
        # Apply channel, spatial, and multi-scale attention
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        x = self.multiscale_attn(x)
        
        # Reshape for multi-head attention
        x_flat = x.flatten(2).transpose(1, 2)  # B, HW, C
        
        # QKV projection
        qkv = self.qkv(x_flat).reshape(B, -1, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # 3, B, num_heads, HW, head_dim
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # Attention computation
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn_weights = attn.clone()  # Save for visualization
        attn = self.dropout(attn)
        
        # Apply attention to values
        out = (attn @ v).transpose(1, 2).reshape(B, -1, self.embed_dim)
        out = self.proj(out)
        out = self.dropout(out)
        
        # Reshape back to spatial format
        out = out.transpose(1, 2).reshape(B, C, H, W)
        
        return out, attn_weights


class BackgroundSuppressionModule(nn.Module):
    """
    Background Suppression Module to combat background noise
    Uses saliency detection and adaptive suppression
    """
    def __init__(self, 
                 channels: int,
                 saliency_threshold: float = 0.7,
                 suppression_factor: float = 0.3):
        super().__init__()
        self.threshold = saliency_threshold
        self.suppression = suppression_factor
        
        # Saliency detection network
        self.saliency_net = nn.Sequential(
            nn.Conv2d(channels, channels // 4, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 4, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # Feature refinement
        self.refine = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Generate saliency map
        saliency = self.saliency_net(x)
        
        # Create background suppression mask
        foreground_mask = (saliency > self.threshold).float()
        background_mask = (saliency <= self.threshold).float()
        
        # Apply adaptive suppression
        x_fg = x * foreground_mask
        x_bg = x * background_mask * self.suppression
        
        # Combine and refine
        x_suppressed = x_fg + x_bg
        x_refined = self.refine(x_suppressed)
        
        return x_refined + x  # Residual connection


class AdaptiveFeatureCompletion(nn.Module):
    """
    Adaptive Feature Completion for occlusion robustness
    Uses attention-based feature completion strategy
    """
    def __init__(self, 
                 channels: int,
                 occlusion_ratio: float = 0.2,
                 completion_strategy: str = 'attention'):
        super().__init__()
        self.occlusion_ratio = occlusion_ratio
        self.strategy = completion_strategy
        
        # Occlusion detection
        self.detection = nn.Sequential(
            nn.Conv2d(channels, channels // 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // 2, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # Feature completion network
        self.completion = nn.Sequential(
            nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels * 2, channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(channels)
        )
        
        # Attention-based fusion
        self.attention_fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.Sigmoid()
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Detect potential occlusion regions
        occlusion_map = self.detection(x)
        
        # Complete features
        x_completed = self.completion(x)
        
        # Adaptive fusion based on attention
        attention_weights = self.attention_fusion(torch.cat([x, x_completed], dim=1))
        
        # Blend original and completed features
        x_out = x * (1 - attention_weights) + x_completed * attention_weights
        
        return x_out


class ResidualAttentionBlock(nn.Module):
    """
    Residual Attention Block with gating mechanisms
    Combines multiple attention types with residual connections
    """
    def __init__(self, 
                 channels: int, 
                 num_heads: int = 8,
                 pool_types: List[str] = ['max', 'avg', 'spectral'],
                 dropout: float = 0.1,
                 stochastic_depth_rate: float = 0.1):
        super().__init__()
        
        self.attention = HybridPooledMultiHeadAttention(
            channels, num_heads, pool_types, dropout
        )
        
        self.background_suppression = BackgroundSuppressionModule(channels)
        self.feature_completion = AdaptiveFeatureCompletion(channels)
        
        # Feed-forward network
        self.ffn = nn.Sequential(
            nn.Conv2d(channels, channels * 4, kernel_size=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(channels * 4, channels, kernel_size=1),
            nn.Dropout(dropout)
        )
        
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        
        # Stochastic depth for regularization
        self.stochastic_depth_rate = stochastic_depth_rate
        
        # Gating mechanism
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid()
        )
    
    def stochastic_depth(self, x: torch.Tensor, residual: torch.Tensor, training: bool) -> torch.Tensor:
        if not training or self.stochastic_depth_rate == 0:
            return x + residual
        
        # Apply stochastic depth
        keep_prob = 1 - self.stochastic_depth_rate
        mask = torch.rand(x.shape[0], 1, 1, 1, device=x.device) < keep_prob
        mask = mask.float() / keep_prob
        
        return x + residual * mask
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, C, H, W = x.shape
        
        # Apply background suppression
        x = self.background_suppression(x)
        
        # Apply feature completion for occlusion robustness
        x = self.feature_completion(x)
        
        # Multi-head attention with residual
        residual = x
        attn_out, attn_weights = self.attention(x)
        
        # Layer norm (convert to B, H, W, C for LayerNorm)
        attn_out_norm = self.norm1(attn_out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = self.stochastic_depth(residual, attn_out_norm, self.training)
        
        # Feed-forward with gating
        residual = x
        ffn_out = self.ffn(x)
        gate = self.gate(x)
        ffn_out = ffn_out * gate
        
        # Layer norm and residual
        ffn_out_norm = self.norm2(ffn_out.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = self.stochastic_depth(residual, ffn_out_norm, self.training)
        
        return x, attn_weights


class MultiScaleFeaturePyramid(nn.Module):
    """
    Multi-Scale Feature Pyramid with attention-based fusion
    Handles scale variation in IP102 dataset
    """
    def __init__(self, 
                 in_channels: int,
                 scales: List[int] = [32, 64, 128, 256],
                 attention_fusion: str = 'weighted'):
        super().__init__()
        self.scales = scales
        self.fusion_type = attention_fusion
        
        # Multi-scale branches
        self.branches = nn.ModuleList()
        for i, scale in enumerate(scales):
            branch = nn.Sequential(
                nn.Conv2d(in_channels, scale, kernel_size=3, padding=1),
                nn.BatchNorm2d(scale),
                nn.ReLU(inplace=True),
                nn.Conv2d(scale, scale, kernel_size=3, padding=1),
                nn.BatchNorm2d(scale),
                nn.ReLU(inplace=True)
            )
            self.branches.append(branch)
        
        # Fusion layers
        total_channels = sum(scales)
        self.fusion = nn.Sequential(
            nn.Conv2d(total_channels, in_channels, kernel_size=1),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )
        
        # Attention weights for adaptive fusion
        if attention_fusion == 'weighted':
            self.attention_weights = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(total_channels, len(scales), kernel_size=1),
                nn.Softmax(dim=1)
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract multi-scale features
        features = []
        for branch in self.branches:
            features.append(branch(x))
        
        # Concatenate all scales
        fused = torch.cat(features, dim=1)
        
        # Apply attention-weighted fusion if enabled
        if self.fusion_type == 'weighted':
            weights = self.attention_weights(fused)
            weighted_features = []
            start_idx = 0
            for i, scale in enumerate(self.scales):
                end_idx = start_idx + scale
                feat = fused[:, start_idx:end_idx]
                weight = weights[:, i:i+1]
                weighted_features.append(feat * weight)
                start_idx = end_idx
            fused = torch.cat(weighted_features, dim=1)
        
        # Final fusion
        out = self.fusion(fused)
        
        return out + x  # Residual connection
