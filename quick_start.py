#!/usr/bin/env python3
"""
Quick Start Script for Pest Image Classification
Automatically runs the complete pipeline: verification -> training -> evaluation
"""

import os
import sys
import subprocess
import time
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"\n{'='*60}")
    print(f"STEP: {description}")
    print(f"{'='*60}")
    print(f"Running: {command}")
    print()
    
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print("✓ SUCCESS")
        if result.stdout:
            print("Output:", result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print("✗ FAILED")
        print("Error:", e.stderr)
        return False

def main():
    """Main quick start function"""
    print("🚀 PEST IMAGE CLASSIFICATION - QUICK START")
    print("=" * 60)
    print("This script will:")
    print("1. Verify CUDA setup")
    print("2. Test dataset loading")
    print("3. Train the model")
    print("4. Evaluate the model")
    print("5. Generate comprehensive results")
    print("=" * 60)
    
    # Configuration
    data_dir = r"D:\Thesis-I\Dataset"
    model_name = "efficientnetv2_s"
    batch_size = 32
    epochs = 50  # Reduced for quick start
    num_workers = 4
    
    # Check if dataset exists
    if not os.path.exists(data_dir):
        print(f"❌ Dataset directory not found: {data_dir}")
        print("Please update the data_dir variable in this script to point to your dataset.")
        return
    
    # Step 1: Verify CUDA setup
    if not run_command("python cuda_verification.py", "CUDA Setup Verification"):
        print("❌ CUDA verification failed. Please check your PyTorch CUDA installation.")
        return
    
    # Step 2: Test dataset loading
    if not run_command("python dataset.py", "Dataset Loading Test"):
        print("❌ Dataset loading failed. Please check your dataset structure.")
        return
    
    # Step 3: Test model creation
    if not run_command("python model.py", "Model Architecture Test"):
        print("❌ Model creation failed. Please check your dependencies.")
        return
    
    # Step 4: Train model
    train_command = f"""python train.py \
        --data_dir "{data_dir}" \
        --model_name {model_name} \
        --batch_size {batch_size} \
        --epochs {epochs} \
        --learning_rate 0.001 \
        --patience 10 \
        --use_amp \
        --num_workers {num_workers}"""
    
    if not run_command(train_command, f"Training Model ({epochs} epochs)"):
        print("❌ Training failed. Check the error messages above.")
        return
    
    # Step 5: Find best model
    models_dir = Path("models")
    if models_dir.exists():
        model_files = list(models_dir.glob("best_model_epoch_*.pth"))
        if model_files:
            best_model = max(model_files, key=lambda x: int(x.stem.split('_')[-1]))
            print(f"✓ Found best model: {best_model}")
            
            # Step 6: Evaluate model
            eval_command = f"""python evaluate.py \
                --model_path "{best_model}" \
                --data_dir "{data_dir}" \
                --batch_size {batch_size} \
                --num_workers {num_workers}"""
            
            if run_command(eval_command, "Model Evaluation"):
                print("\n🎉 QUICK START COMPLETED SUCCESSFULLY!")
                print("=" * 60)
                print("Results saved in:")
                print("- models/: Trained model checkpoints")
                print("- evaluation_results/: Evaluation plots and metrics")
                print("- runs/: TensorBoard logs")
                print("- training_results.json: Training history")
                print("\nTo view training progress:")
                print("tensorboard --logdir runs")
                print("=" * 60)
            else:
                print("❌ Evaluation failed. Check the error messages above.")
        else:
            print("❌ No trained model found. Training may have failed.")
    else:
        print("❌ Models directory not found. Training may have failed.")

def quick_test():
    """Quick test mode - runs with minimal epochs for testing"""
    print("🧪 QUICK TEST MODE")
    print("Running with minimal settings for testing...")
    
    # Override settings for quick test
    global epochs
    epochs = 5  # Very short training for testing
    
    main()

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        quick_test()
    else:
        main()