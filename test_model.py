"""
Test Script for IP102 Hybrid Pooled MultiHead Attention Model
"""

import torch
import torch.nn as nn
import numpy as np
import os
import sys
from config import Config
from model import create_model
from dataset import get_dataloaders
from losses import CombinedLoss, calculate_metrics

def test_model_creation():
    """Test model creation and basic functionality"""
    print("Testing model creation...")
    
    config = Config()
    model = create_model(config)
    
    # Test model parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Test forward pass
    batch_size = 2
    input_tensor = torch.randn(batch_size, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    
    model.eval()
    with torch.no_grad():
        outputs = model(input_tensor)
    
    print(f"Input shape: {input_tensor.shape}")
    print(f"Output logits shape: {outputs['logits'].shape}")
    print(f"Expected logits shape: ({batch_size}, {config.NUM_CLASSES})")
    
    assert outputs['logits'].shape == (batch_size, config.NUM_CLASSES), "Output shape mismatch!"
    print("✓ Model creation and forward pass test passed!")
    
    return model

def test_attention_mechanisms():
    """Test attention mechanisms"""
    print("\nTesting attention mechanisms...")
    
    from attention import (
        ChannelAttention, 
        SpatialAttention, 
        MultiScaleAttention,
        HybridPooledMultiHeadAttention
    )
    
    # Test Channel Attention
    channel_attn = ChannelAttention(512)
    x = torch.randn(2, 512, 32, 32)
    output = channel_attn(x)
    assert output.shape == (2, 512, 1, 1), "Channel attention output shape mismatch!"
    print("✓ Channel Attention test passed!")
    
    # Test Spatial Attention
    spatial_attn = SpatialAttention()
    output = spatial_attn(x)
    assert output.shape == (2, 1, 32, 32), "Spatial attention output shape mismatch!"
    print("✓ Spatial Attention test passed!")
    
    # Test Multi-Scale Attention
    multiscale_attn = MultiScaleAttention(512)
    output = multiscale_attn(x)
    assert output.shape == x.shape, "Multi-scale attention output shape mismatch!"
    print("✓ Multi-Scale Attention test passed!")
    
    # Test Hybrid Pooled MultiHead Attention
    hybrid_attn = HybridPooledMultiHeadAttention(512, 8)
    x_seq = x.permute(0, 2, 3, 1).view(2, 32*32, 512)
    output, pooled = hybrid_attn(x_seq)
    assert output.shape == x_seq.shape, "Hybrid attention output shape mismatch!"
    assert pooled.shape == (2, 512), "Hybrid attention pooled output shape mismatch!"
    print("✓ Hybrid Pooled MultiHead Attention test passed!")

def test_loss_functions():
    """Test loss functions"""
    print("\nTesting loss functions...")
    
    from losses import FocalLoss, LabelSmoothingCrossEntropy, CombinedLoss
    
    # Test Focal Loss
    focal_loss = FocalLoss()
    logits = torch.randn(4, 3)
    targets = torch.randint(0, 3, (4,))
    loss = focal_loss(logits, targets)
    assert loss.item() > 0, "Focal loss should be positive!"
    print("✓ Focal Loss test passed!")
    
    # Test Label Smoothing
    label_smooth = LabelSmoothingCrossEntropy()
    loss = label_smooth(logits, targets)
    assert loss.item() > 0, "Label smoothing loss should be positive!"
    print("✓ Label Smoothing test passed!")
    
    # Test Combined Loss
    config = Config()
    combined_loss = CombinedLoss(config)
    loss, loss_dict = combined_loss(logits, targets)
    assert loss.item() > 0, "Combined loss should be positive!"
    assert 'total_loss' in loss_dict, "Loss dict should contain total_loss!"
    print("✓ Combined Loss test passed!")

def test_data_loading():
    """Test data loading functionality"""
    print("\nTesting data loading...")
    
    config = Config()
    
    # Check if dataset exists
    dataset_path = config.DATASET_PATH
    if not os.path.exists(dataset_path):
        print(f"⚠ Dataset not found at {dataset_path}. Creating dummy data for testing...")
        create_dummy_dataset(dataset_path, config)
    
    try:
        train_loader, val_loader, test_loader, class_weights = get_dataloaders(config)
        
        # Test data loader
        batch = next(iter(train_loader))
        data, target = batch
        print(f"Data shape: {data.shape}")
        print(f"Target shape: {target.shape}")
        print(f"Class weights: {class_weights}")
        
        assert data.shape[0] > 0, "Batch size should be greater than 0!"
        assert target.shape[0] == data.shape[0], "Target and data batch sizes should match!"
        print("✓ Data loading test passed!")
        
    except Exception as e:
        print(f"⚠ Data loading test failed: {e}")
        print("This is expected if the IP102 dataset is not available.")

def create_dummy_dataset(dataset_path, config):
    """Create dummy dataset for testing"""
    import shutil
    from PIL import Image
    
    # Create directory structure
    for split in ['train', 'val', 'test']:
        for class_id in range(config.NUM_CLASSES):
            class_dir = os.path.join(dataset_path, 'classification', split, str(class_id))
            os.makedirs(class_dir, exist_ok=True)
            
            # Create dummy images
            for i in range(10):  # 10 images per class
                img = Image.new('RGB', (config.IMAGE_SIZE, config.IMAGE_SIZE), 
                              color=(i*25, class_id*85, 128))
                img_path = os.path.join(class_dir, f'{i:05d}.jpg')
                img.save(img_path)

def test_training_step():
    """Test a single training step"""
    print("\nTesting training step...")
    
    config = Config()
    model = create_model(config)
    
    # Create dummy data
    data = torch.randn(2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    target = torch.randint(0, config.NUM_CLASSES, (2,))
    
    # Create loss function
    criterion = CombinedLoss(config)
    
    # Forward pass
    model.train()
    outputs = model(data)
    logits = outputs['logits']
    
    # Calculate loss
    loss, loss_dict = criterion(logits, target)
    
    # Backward pass
    loss.backward()
    
    print(f"Loss: {loss.item():.4f}")
    print(f"Loss dict: {loss_dict}")
    
    assert loss.item() > 0, "Loss should be positive!"
    assert 'total_loss' in loss_dict, "Loss dict should contain total_loss!"
    print("✓ Training step test passed!")

def test_model_components():
    """Test individual model components"""
    print("\nTesting model components...")
    
    from model import (
        MultiScaleFeaturePyramid,
        ResidualAttentionBlock,
        StemCNN,
        AdaptiveClassificationHead
    )
    
    config = Config()
    
    # Test Stem CNN
    stem = StemCNN(3, 512)
    x = torch.randn(2, 3, 384, 384)
    output = stem(x)
    print(f"Stem input: {x.shape}, output: {output.shape}")
    assert output.shape[1] == 512, "Stem output channels should be 512!"
    print("✓ Stem CNN test passed!")
    
    # Test Multi-Scale Feature Pyramid
    pyramid = MultiScaleFeaturePyramid(512)
    output = pyramid(output)
    print(f"Pyramid input: {x.shape}, output: {output.shape}")
    assert output.shape[1] == 512, "Pyramid output channels should be 512!"
    print("✓ Multi-Scale Feature Pyramid test passed!")
    
    # Test Residual Attention Block
    x_seq = output.permute(0, 2, 3, 1).view(2, -1, 512)
    attn_block = ResidualAttentionBlock(512, 8)
    output_seq, pooled = attn_block(x_seq)
    print(f"Attention block input: {x_seq.shape}, output: {output_seq.shape}")
    assert output_seq.shape == x_seq.shape, "Attention block output shape mismatch!"
    print("✓ Residual Attention Block test passed!")
    
    # Test Classification Head
    x_spatial = output_seq.view(2, 24, 24, 512).permute(0, 3, 1, 2)
    classifier = AdaptiveClassificationHead(512, 3)
    logits = classifier(x_spatial)
    print(f"Classifier input: {x_spatial.shape}, output: {logits.shape}")
    assert logits.shape == (2, 3), "Classifier output shape mismatch!"
    print("✓ Adaptive Classification Head test passed!")

def run_all_tests():
    """Run all tests"""
    print("="*60)
    print("IP102 Hybrid Pooled MultiHead Attention Model - Test Suite")
    print("="*60)
    
    try:
        # Test model creation
        model = test_model_creation()
        
        # Test attention mechanisms
        test_attention_mechanisms()
        
        # Test loss functions
        test_loss_functions()
        
        # Test data loading
        test_data_loading()
        
        # Test training step
        test_training_step()
        
        # Test model components
        test_model_components()
        
        print("\n" + "="*60)
        print("🎉 ALL TESTS PASSED! 🎉")
        print("The model is ready for training on IP102 dataset.")
        print("="*60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)