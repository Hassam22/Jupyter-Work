#!/usr/bin/env python3
"""
CUDA Setup Verification Script for Pest Image Classification
Verifies PyTorch CUDA installation and GPU availability for RTX 3050
"""

import torch
import sys
import platform

def verify_cuda_setup():
    """Verify CUDA setup and GPU availability"""
    print("=" * 60)
    print("CUDA SETUP VERIFICATION FOR PEST CLASSIFICATION")
    print("=" * 60)
    
    # System Information
    print(f"Python Version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"PyTorch Version: {torch.__version__}")
    
    # CUDA Availability
    cuda_available = torch.cuda.is_available()
    print(f"CUDA Available: {cuda_available}")
    
    if cuda_available:
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"cuDNN Version: {torch.backends.cudnn.version()}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            gpu_name = torch.cuda.get_device_name(i)
            gpu_memory = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"GPU {i}: {gpu_name} ({gpu_memory:.1f} GB)")
            
        # Test tensor operations
        try:
            device = torch.device("cuda:0")
            test_tensor = torch.randn(1000, 1000).to(device)
            result = torch.mm(test_tensor, test_tensor.t())
            print("✓ CUDA tensor operations working correctly")
            
            # Memory test
            torch.cuda.empty_cache()
            print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB total")
            print(f"✓ Available Memory: {torch.cuda.memory_reserved(0) / 1024**3:.1f} GB")
            
        except Exception as e:
            print(f"✗ CUDA test failed: {e}")
            return False
    else:
        print("✗ CUDA not available. Please install PyTorch with CUDA support.")
        return False
    
    print("=" * 60)
    print("✓ CUDA SETUP VERIFIED - Ready for training!")
    print("=" * 60)
    return True

if __name__ == "__main__":
    verify_cuda_setup()