"""
Demo Script for IP102 Hybrid Pooled MultiHead Attention Model
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

from config import Config
from model import create_model
from dataset import get_transforms
from attention import HybridPooledMultiHeadAttention

def create_sample_image(size=384, class_id=0):
    """Create a sample image for demonstration"""
    # Create a simple colored image based on class
    colors = [
        [255, 100, 100],  # Red for class 0
        [100, 255, 100],  # Green for class 1
        [100, 100, 255]   # Blue for class 2
    ]
    
    img = np.ones((size, size, 3), dtype=np.uint8)
    color = colors[class_id % 3]
    
    # Create a pattern
    for i in range(size):
        for j in range(size):
            # Create a simple pattern
            if (i + j) % 50 < 25:
                img[i, j] = color
            else:
                img[i, j] = [255, 255, 255]
    
    return Image.fromarray(img)

def demonstrate_model():
    """Demonstrate the model capabilities"""
    print("="*60)
    print("IP102 Hybrid Pooled MultiHead Attention Model - Demo")
    print("="*60)
    
    # Load configuration
    config = Config()
    print(f"Configuration loaded: {config.NUM_CLASSES} classes, {config.IMAGE_SIZE}x{config.IMAGE_SIZE} images")
    
    # Create model
    print("\nCreating model...")
    model = create_model(config)
    model.eval()
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Create sample images
    print("\nCreating sample images...")
    sample_images = []
    for class_id in range(config.NUM_CLASSES):
        img = create_sample_image(config.IMAGE_SIZE, class_id)
        sample_images.append(img)
    
    # Get transforms
    transform = get_transforms(config, 'test')
    
    # Process images
    print("Processing images...")
    processed_images = []
    for img in sample_images:
        img_array = np.array(img)
        transformed = transform(image=img_array)
        processed_images.append(transformed['image'])
    
    # Stack into batch
    batch = torch.stack(processed_images)
    print(f"Batch shape: {batch.shape}")
    
    # Forward pass
    print("Running forward pass...")
    with torch.no_grad():
        outputs = model(batch)
        logits = outputs['logits']
        probabilities = F.softmax(logits, dim=1)
        predictions = torch.argmax(logits, dim=1)
    
    # Display results
    print("\nResults:")
    print("-" * 40)
    for i in range(config.NUM_CLASSES):
        pred_class = predictions[i].item()
        confidence = probabilities[i, pred_class].item()
        print(f"Image {i+1} (True Class {i}):")
        print(f"  Predicted Class: {pred_class}")
        print(f"  Confidence: {confidence:.4f}")
        print(f"  Probabilities: {probabilities[i].numpy()}")
        print()
    
    # Demonstrate attention mechanisms
    print("Demonstrating attention mechanisms...")
    attention_info = model.get_attention_maps(batch)
    
    print(f"Number of attention blocks: {len(attention_info['attention_maps'])}")
    print(f"Attention map shape: {attention_info['attention_maps'][0].shape}")
    print(f"Saliency map shape: {attention_info['saliency_map'].shape}")
    print(f"Occlusion map shape: {attention_info['occlusion_map'].shape}")
    
    # Create visualization
    print("Creating visualization...")
    fig, axes = plt.subplots(2, config.NUM_CLASSES, figsize=(15, 8))
    
    for i in range(config.NUM_CLASSES):
        # Original image
        img = sample_images[i]
        axes[0, i].imshow(img)
        axes[0, i].set_title(f'Class {i} (Pred: {predictions[i].item()})')
        axes[0, i].axis('off')
        
        # Saliency map
        saliency = attention_info['saliency_map'][i, 0].numpy()
        axes[1, i].imshow(saliency, cmap='hot')
        axes[1, i].set_title(f'Saliency Map')
        axes[1, i].axis('off')
    
    plt.tight_layout()
    plt.savefig('demo_results.png', dpi=150, bbox_inches='tight')
    print("Visualization saved as 'demo_results.png'")
    
    # Demonstrate individual attention components
    print("\nDemonstrating individual attention components...")
    
    # Test HybridPooledMultiHeadAttention
    print("Testing HybridPooledMultiHeadAttention...")
    hybrid_attn = HybridPooledMultiHeadAttention(
        embed_dim=config.EMBED_DIM,
        num_heads=config.NUM_HEADS,
        pool_types=config.POOL_TYPES
    )
    
    # Create sample input
    B, C, H, W = 2, config.EMBED_DIM, 24, 24
    x = torch.randn(B, H, W, C)
    
    with torch.no_grad():
        output, pooled = hybrid_attn(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Pooled output shape: {pooled.shape}")
    print("✓ HybridPooledMultiHeadAttention working correctly!")
    
    print("\n" + "="*60)
    print("🎉 DEMO COMPLETED SUCCESSFULLY! 🎉")
    print("The model is ready for training on the IP102 dataset.")
    print("="*60)

def show_model_architecture():
    """Show the model architecture"""
    print("\nModel Architecture:")
    print("-" * 40)
    print("Input (384×384×3)")
    print("    ↓")
    print("Stem CNN")
    print("    ↓")
    print("MultiScaleFeaturePyramid")
    print("    ↓")
    print("BackgroundSuppressionModule")
    print("    ↓")
    print("AdaptiveFeatureCompletion")
    print("    ↓")
    print("ResidualAttentionBlocks (×4)")
    print("    ↓")
    print("AdaptiveClassificationHead")
    print("    ↓")
    print("Output (3 classes)")
    print("-" * 40)

if __name__ == "__main__":
    # Show architecture
    show_model_architecture()
    
    # Run demonstration
    demonstrate_model()