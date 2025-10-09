"""
Setup Verification Script

Run this script to verify:
1. CUDA/GPU availability
2. Required packages installation
3. Dataset accessibility
4. Model creation
5. Data pipeline
"""

import sys
from pathlib import Path


def check_python_version():
    """Check Python version"""
    print("\n" + "="*80)
    print("1. CHECKING PYTHON VERSION")
    print("="*80)
    
    version = sys.version_info
    print(f"Python Version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major == 3 and version.minor >= 8:
        print("✓ Python version is compatible (3.8+)")
        return True
    else:
        print("✗ Python version must be 3.8 or higher")
        return False


def check_packages():
    """Check if all required packages are installed"""
    print("\n" + "="*80)
    print("2. CHECKING REQUIRED PACKAGES")
    print("="*80)
    
    required_packages = {
        'torch': '2.0.0',
        'torchvision': '0.15.0',
        'timm': '0.9.0',
        'albumentations': '1.3.0',
        'cv2': '4.8.0',
        'PIL': '10.0.0',
        'numpy': '1.24.0',
        'sklearn': '1.3.0',
        'matplotlib': '3.7.0',
        'seaborn': '0.12.0',
        'tqdm': '4.65.0',
        'tensorboard': '2.13.0'
    }
    
    all_installed = True
    
    for package, min_version in required_packages.items():
        try:
            if package == 'cv2':
                import cv2
                version = cv2.__version__
                print(f"✓ opencv-python: {version}")
            elif package == 'PIL':
                from PIL import Image
                import PIL
                version = PIL.__version__
                print(f"✓ Pillow: {version}")
            elif package == 'sklearn':
                import sklearn
                version = sklearn.__version__
                print(f"✓ scikit-learn: {version}")
            else:
                module = __import__(package)
                version = module.__version__
                print(f"✓ {package}: {version}")
        except ImportError:
            print(f"✗ {package}: NOT INSTALLED (required >= {min_version})")
            all_installed = False
        except AttributeError:
            print(f"✓ {package}: Installed (version check failed)")
    
    return all_installed


def check_cuda():
    """Check CUDA availability and GPU info"""
    print("\n" + "="*80)
    print("3. CHECKING CUDA/GPU SETUP")
    print("="*80)
    
    try:
        import torch
        
        cuda_available = torch.cuda.is_available()
        print(f"CUDA Available: {cuda_available}")
        
        if cuda_available:
            print(f"CUDA Version: {torch.version.cuda}")
            print(f"PyTorch Version: {torch.__version__}")
            print(f"GPU Count: {torch.cuda.device_count()}")
            print(f"GPU Name: {torch.cuda.get_device_name(0)}")
            
            # Memory info
            total_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
            print(f"Total GPU Memory: {total_memory:.2f} GB")
            
            # Test computation
            x = torch.randn(100, 100).cuda()
            y = torch.randn(100, 100).cuda()
            z = torch.matmul(x, y)
            print("✓ GPU computation test passed")
            
            # Mixed precision check
            from torch.cuda.amp import autocast
            with autocast():
                z = torch.matmul(x, y)
            print("✓ Mixed Precision (AMP) supported")
            
            return True
        else:
            print("✗ CUDA not available - Training will be very slow on CPU")
            return False
            
    except Exception as e:
        print(f"✗ Error checking CUDA: {e}")
        return False


def check_dataset(data_root: str = r'D:\Thesis-I\Dataset'):
    """Check if dataset is accessible"""
    print("\n" + "="*80)
    print("4. CHECKING DATASET")
    print("="*80)
    
    data_root = Path(data_root)
    
    if not data_root.exists():
        print(f"✗ Dataset root not found: {data_root}")
        print(f"  Please ensure dataset is at: {data_root}")
        return False
    
    print(f"✓ Dataset root found: {data_root}")
    
    # Check classification folder
    class_dir = data_root / 'classification'
    if not class_dir.exists():
        print(f"✗ Classification folder not found: {class_dir}")
        return False
    print(f"✓ Classification folder found")
    
    # Check splits
    splits = ['train', 'val', 'test']
    for split in splits:
        split_dir = class_dir / split
        if not split_dir.exists():
            print(f"✗ {split.capitalize()} folder not found: {split_dir}")
            return False
        print(f"✓ {split.capitalize()} folder found")
        
        # Count classes
        class_folders = [d for d in split_dir.iterdir() if d.is_dir()]
        print(f"  - Classes: {len(class_folders)}")
        
        # Count images in first 10 classes
        total_images = 0
        for i in range(1, min(11, len(class_folders) + 1)):
            class_folder = split_dir / str(i)
            if class_folder.exists():
                images = list(class_folder.glob('*.jpg'))
                total_images += len(images)
        print(f"  - Images (first 10 classes): {total_images}")
    
    # Check text files
    text_files = ['classes.txt', 'train.txt', 'val.txt', 'test.txt']
    for txt_file in text_files:
        file_path = data_root / txt_file
        if file_path.exists():
            print(f"✓ {txt_file} found")
        else:
            print(f"⚠ {txt_file} not found (optional)")
    
    return True


def check_model():
    """Test model creation"""
    print("\n" + "="*80)
    print("5. CHECKING MODEL CREATION")
    print("="*80)
    
    try:
        import torch
        from model import create_model
        
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        print("Creating EfficientNetV2-S model...")
        model = create_model(
            num_classes=10,
            model_name='tf_efficientnetv2_s',
            pretrained=True,
            device=device
        )
        
        # Test forward pass
        dummy_input = torch.randn(2, 3, 224, 224).to(device)
        output = model(dummy_input)
        
        print(f"✓ Model created successfully")
        print(f"  Input shape: {dummy_input.shape}")
        print(f"  Output shape: {output.shape}")
        print(f"  Expected output shape: torch.Size([2, 10])")
        
        if output.shape == torch.Size([2, 10]):
            print("✓ Model forward pass test passed")
            return True
        else:
            print("✗ Unexpected output shape")
            return False
            
    except Exception as e:
        print(f"✗ Error creating model: {e}")
        import traceback
        traceback.print_exc()
        return False


def check_dataloader():
    """Test data loading pipeline"""
    print("\n" + "="*80)
    print("6. CHECKING DATA PIPELINE")
    print("="*80)
    
    try:
        from dataset import create_dataloaders
        
        data_root = r'D:\Thesis-I\Dataset'
        
        print("Creating data loaders...")
        train_loader, val_loader, test_loader = create_dataloaders(
            root_dir=data_root,
            batch_size=8,
            num_workers=0,  # Use 0 for testing
            img_size=224,
            num_classes=10
        )
        
        print(f"✓ Data loaders created")
        print(f"  Train batches: {len(train_loader)}")
        print(f"  Val batches: {len(val_loader)}")
        print(f"  Test batches: {len(test_loader)}")
        
        # Test loading a batch
        images, labels = next(iter(train_loader))
        print(f"\n✓ Sample batch loaded successfully")
        print(f"  Images shape: {images.shape}")
        print(f"  Labels shape: {labels.shape}")
        print(f"  Image value range: [{images.min():.3f}, {images.max():.3f}]")
        print(f"  Unique labels: {torch.unique(labels).tolist()}")
        
        return True
        
    except Exception as e:
        print(f"✗ Error in data pipeline: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all checks"""
    print("\n" + "#"*80)
    print("#" + " "*78 + "#")
    print("#" + " "*20 + "IP102 PEST CLASSIFICATION SETUP" + " "*27 + "#")
    print("#" + " "*78 + "#")
    print("#"*80)
    
    results = {}
    
    # Run checks
    results['Python'] = check_python_version()
    results['Packages'] = check_packages()
    results['CUDA/GPU'] = check_cuda()
    results['Dataset'] = check_dataset()
    results['Model'] = check_model()
    results['DataLoader'] = check_dataloader()
    
    # Summary
    print("\n" + "="*80)
    print("SETUP VERIFICATION SUMMARY")
    print("="*80)
    
    for check, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{check:15} : {status}")
    
    print("="*80)
    
    all_passed = all(results.values())
    
    if all_passed:
        print("\n🎉 SUCCESS! All checks passed. You're ready to train!")
        print("\nNext steps:")
        print("1. Run: python train.py")
        print("2. Monitor training in TensorBoard: tensorboard --logdir=D:\\Thesis-I\\Dataset\\logs")
        print("3. After training, evaluate: python evaluate.py")
    else:
        print("\n⚠ WARNING! Some checks failed. Please fix the issues above.")
        print("\nCommon solutions:")
        print("- Missing packages: pip install -r requirements.txt")
        print("- CUDA issues: Reinstall PyTorch with CUDA support")
        print("- Dataset issues: Verify dataset path and structure")
    
    print("\n" + "="*80 + "\n")


if __name__ == "__main__":
    main()
