"""
CUDA Setup Verification for RTX 3050
This script verifies CUDA installation and GPU availability for deep learning training.
"""

import torch
import torchvision
import sys
import platform

def check_cuda_setup():
    """Comprehensive CUDA and PyTorch setup verification"""
    print("=" * 60)
    print("CUDA SETUP VERIFICATION FOR RTX 3050")
    print("=" * 60)
    
    # System information
    print(f"Python Version: {sys.version}")
    print(f"Platform: {platform.platform()}")
    print(f"PyTorch Version: {torch.__version__}")
    print(f"TorchVision Version: {torchvision.__version__}")
    
    # CUDA availability
    print(f"\nCUDA Available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"CUDA Version: {torch.version.cuda}")
        print(f"cuDNN Version: {torch.backends.cudnn.version()}")
        print(f"Number of GPUs: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            gpu_props = torch.cuda.get_device_properties(i)
            print(f"\nGPU {i}: {gpu_props.name}")
            print(f"  Memory: {gpu_props.total_memory / 1024**3:.1f} GB")
            print(f"  Compute Capability: {gpu_props.major}.{gpu_props.minor}")
            print(f"  Multi-processors: {gpu_props.multi_processor_count}")
        
        # Test tensor operations on GPU
        print("\n" + "=" * 40)
        print("TESTING GPU OPERATIONS")
        print("=" * 40)
        
        try:
            # Create test tensors
            x = torch.randn(1000, 1000).cuda()
            y = torch.randn(1000, 1000).cuda()
            
            # Test basic operations
            z = torch.mm(x, y)
            print("✓ Matrix multiplication on GPU: SUCCESS")
            
            # Test mixed precision
            with torch.cuda.amp.autocast():
                z_amp = torch.mm(x, y)
            print("✓ Mixed precision (AMP) support: SUCCESS")
            
            # Memory info
            print(f"GPU Memory Allocated: {torch.cuda.memory_allocated() / 1024**2:.1f} MB")
            print(f"GPU Memory Cached: {torch.cuda.memory_reserved() / 1024**2:.1f} MB")
            
        except Exception as e:
            print(f"✗ GPU operations failed: {e}")
            return False
            
    else:
        print("✗ CUDA not available. Please install CUDA-enabled PyTorch.")
        print("Install command: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")
        return False
    
    print("\n" + "=" * 60)
    print("SETUP VERIFICATION COMPLETE")
    print("=" * 60)
    return True

if __name__ == "__main__":
    success = check_cuda_setup()
    if success:
        print("✓ Your system is ready for deep learning training!")
    else:
        print("✗ Please fix the issues above before proceeding.")
        sys.exit(1)