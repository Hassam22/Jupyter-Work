"""
Complete Pipeline Runner for Pest Classification System
Automates the entire workflow from setup verification to final evaluation.
"""

import os
import sys
import time
import subprocess
import argparse
from pathlib import Path
from typing import Dict, List

def run_command(command: str, description: str, check_success: bool = True) -> bool:
    """Run a command and handle output"""
    print(f"\n{'='*60}")
    print(f"🔄 {description}")
    print(f"{'='*60}")
    print(f"Command: {command}")
    print("-" * 60)
    
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=False,
            text=True,
            check=check_success
        )
        
        if result.returncode == 0:
            print(f"✅ {description} - SUCCESS")
            return True
        else:
            print(f"❌ {description} - FAILED")
            return False
            
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} - FAILED with error: {e}")
        return False
    except Exception as e:
        print(f"❌ {description} - UNEXPECTED ERROR: {e}")
        return False

def check_requirements() -> bool:
    """Check if all required files exist"""
    required_files = [
        'requirements.txt',
        'cuda_check.py',
        'dataset.py',
        'model.py',
        'train.py',
        'evaluate.py'
    ]
    
    print("\n🔍 Checking required files...")
    missing_files = []
    
    for file in required_files:
        if not Path(file).exists():
            missing_files.append(file)
        else:
            print(f"✅ {file}")
    
    if missing_files:
        print(f"\n❌ Missing files: {missing_files}")
        return False
    
    print("✅ All required files found!")
    return True

def install_dependencies() -> bool:
    """Install required dependencies"""
    return run_command(
        "pip install -r requirements.txt",
        "Installing dependencies"
    )

def verify_cuda() -> bool:
    """Verify CUDA setup"""
    return run_command(
        "python cuda_check.py",
        "Verifying CUDA setup"
    )

def test_dataset_loading(data_dir: str) -> bool:
    """Test dataset loading"""
    return run_command(
        f"python dataset.py",
        "Testing dataset loading",
        check_success=False  # Dataset test might fail if path is incorrect
    )

def test_model_creation() -> bool:
    """Test model creation"""
    return run_command(
        "python model.py",
        "Testing model architectures"
    )

def run_training(data_dir: str, model_type: str, epochs: int, batch_size: int = None) -> bool:
    """Run model training"""
    command = f"python train.py --data_dir \"{data_dir}\" --model_type {model_type} --epochs {epochs}"
    
    if batch_size:
        command += f" --batch_size {batch_size}"
    
    return run_command(
        command,
        f"Training {model_type} model for {epochs} epochs"
    )

def run_evaluation(data_dir: str, model_path: str, model_type: str) -> bool:
    """Run model evaluation"""
    return run_command(
        f"python evaluate.py --data_dir \"{data_dir}\" --model_path \"{model_path}\" --model_type {model_type}",
        "Evaluating trained model"
    )

def print_banner():
    """Print welcome banner"""
    banner = """
    ╔══════════════════════════════════════════════════════════════╗
    ║                                                              ║
    ║        🐛 PEST CLASSIFICATION SYSTEM - IP102 DATASET        ║
    ║                                                              ║
    ║    State-of-the-Art Deep Learning for Agricultural Pests    ║
    ║              Optimized for NVIDIA RTX 3050                  ║
    ║                   Target: >99% Accuracy                     ║
    ║                                                              ║
    ╚══════════════════════════════════════════════════════════════╝
    """
    print(banner)

def print_summary(results: Dict[str, bool], start_time: float):
    """Print execution summary"""
    end_time = time.time()
    total_time = end_time - start_time
    
    print(f"\n{'='*80}")
    print("🏁 PIPELINE EXECUTION SUMMARY")
    print(f"{'='*80}")
    
    success_count = sum(results.values())
    total_steps = len(results)
    
    print(f"⏱️  Total execution time: {total_time/3600:.2f} hours ({total_time/60:.1f} minutes)")
    print(f"📊 Success rate: {success_count}/{total_steps} ({success_count/total_steps*100:.1f}%)")
    
    print(f"\n📋 Step-by-step results:")
    for step, success in results.items():
        status = "✅ SUCCESS" if success else "❌ FAILED"
        print(f"  {step}: {status}")
    
    if all(results.values()):
        print(f"\n🎉 PIPELINE COMPLETED SUCCESSFULLY!")
        print("🚀 Your pest classification system is ready!")
        print("📊 Check the evaluation results for model performance metrics.")
    else:
        print(f"\n⚠️  PIPELINE COMPLETED WITH ISSUES")
        print("🔧 Please review the failed steps and fix any issues.")
        
    print(f"{'='*80}")

def main():
    """Main pipeline execution"""
    parser = argparse.ArgumentParser(description='Run Complete Pest Classification Pipeline')
    parser.add_argument('--data_dir', type=str, default='D:/Thesis-I/Dataset',
                       help='Path to dataset directory')
    parser.add_argument('--model_type', type=str, default='efficientnetv2',
                       choices=['efficientnetv2', 'convnext', 'swin'],
                       help='Model architecture to use')
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=None,
                       help='Batch size (auto-selected if not specified)')
    parser.add_argument('--skip_install', action='store_true',
                       help='Skip dependency installation')
    parser.add_argument('--skip_training', action='store_true',
                       help='Skip training (use existing model)')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to existing model (if skipping training)')
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Start timer
    start_time = time.time()
    
    # Results tracking
    results = {}
    
    # Step 1: Check requirements
    results['File Check'] = check_requirements()
    if not results['File Check']:
        print("❌ Cannot proceed without required files!")
        sys.exit(1)
    
    # Step 2: Install dependencies (optional)
    if not args.skip_install:
        results['Dependency Installation'] = install_dependencies()
        if not results['Dependency Installation']:
            print("⚠️  Dependency installation failed. Continuing anyway...")
    else:
        print("⏭️  Skipping dependency installation")
        results['Dependency Installation'] = True
    
    # Step 3: Verify CUDA
    results['CUDA Verification'] = verify_cuda()
    if not results['CUDA Verification']:
        print("❌ CUDA verification failed! Training may not work properly.")
        response = input("Continue anyway? (y/N): ")
        if response.lower() != 'y':
            sys.exit(1)
    
    # Step 4: Test dataset loading
    results['Dataset Loading Test'] = test_dataset_loading(args.data_dir)
    if not results['Dataset Loading Test']:
        print("⚠️  Dataset loading test failed. Please check dataset path and structure.")
        print(f"Expected path: {args.data_dir}")
        response = input("Continue anyway? (y/N): ")
        if response.lower() != 'y':
            sys.exit(1)
    
    # Step 5: Test model creation
    results['Model Creation Test'] = test_model_creation()
    if not results['Model Creation Test']:
        print("❌ Model creation test failed!")
        sys.exit(1)
    
    # Step 6: Training (optional)
    if not args.skip_training:
        print(f"\n🚀 Starting training with {args.model_type} model...")
        print(f"📊 Configuration:")
        print(f"   - Model: {args.model_type}")
        print(f"   - Epochs: {args.epochs}")
        print(f"   - Batch size: {args.batch_size or 'Auto-selected'}")
        print(f"   - Data directory: {args.data_dir}")
        
        results['Model Training'] = run_training(
            args.data_dir, 
            args.model_type, 
            args.epochs, 
            args.batch_size
        )
        
        if not results['Model Training']:
            print("❌ Training failed!")
            response = input("Continue with evaluation using existing model? (y/N): ")
            if response.lower() != 'y':
                sys.exit(1)
    else:
        print("⏭️  Skipping training")
        results['Model Training'] = True
    
    # Step 7: Evaluation
    if args.model_path:
        model_path = args.model_path
    else:
        # Use default model path
        model_path = f"{args.data_dir}/models/best_model.pth"
        # For Windows paths, ensure proper formatting
        model_path = model_path.replace('/', '\\') if '\\' in args.data_dir else model_path
    
    print(f"\n📊 Starting evaluation...")
    print(f"   - Model path: {model_path}")
    print(f"   - Model type: {args.model_type}")
    
    results['Model Evaluation'] = run_evaluation(
        args.data_dir,
        model_path,
        args.model_type
    )
    
    if not results['Model Evaluation']:
        print("❌ Evaluation failed!")
        print(f"Please check if model exists at: {model_path}")
    
    # Print final summary
    print_summary(results, start_time)
    
    # Final instructions
    if all(results.values()):
        print(f"\n📁 Results Location:")
        print(f"   - Model: {model_path}")
        print(f"   - Evaluation: ./evaluation_results/")
        print(f"   - Training logs: {args.data_dir}/models/")
        
        print(f"\n🎯 Next Steps:")
        print("   1. Check evaluation_results/evaluation_dashboard.html for interactive results")
        print("   2. Review training_history.png for training progress")
        print("   3. Examine confusion matrix and per-class metrics")
        print("   4. If accuracy < 99%, consider training longer or adjusting hyperparameters")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Pipeline interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n💥 Unexpected error: {e}")
        sys.exit(1)