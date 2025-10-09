"""
One-Click Training and Evaluation Script

This script provides a simple interface to:
1. Verify setup
2. Train the model
3. Evaluate the model
4. Generate all visualizations
"""

import argparse
import sys
from pathlib import Path


def verify_setup():
    """Run setup verification"""
    print("\n🔍 Running setup verification...\n")
    from test_setup import main as test_main
    test_main()


def train_model():
    """Train the model"""
    print("\n🚀 Starting training...\n")
    from train import main as train_main
    train_main()


def evaluate_model():
    """Evaluate the model"""
    print("\n📊 Starting evaluation...\n")
    from evaluate import main as eval_main
    eval_main()


def full_pipeline():
    """Run complete pipeline: verify -> train -> evaluate"""
    print("\n" + "="*80)
    print("FULL TRAINING PIPELINE")
    print("="*80)
    
    # Step 1: Verify
    print("\n[STEP 1/3] Verifying setup...")
    verify_setup()
    
    input("\nPress Enter to continue with training, or Ctrl+C to abort...")
    
    # Step 2: Train
    print("\n[STEP 2/3] Training model...")
    train_model()
    
    # Step 3: Evaluate
    print("\n[STEP 3/3] Evaluating model...")
    evaluate_model()
    
    print("\n" + "="*80)
    print("✅ PIPELINE COMPLETE!")
    print("="*80)
    print("\nResults saved to:")
    print("  - Models: D:\\Thesis-I\\Dataset\\models\\")
    print("  - Logs: D:\\Thesis-I\\Dataset\\logs\\")
    print("  - Results: D:\\Thesis-I\\Dataset\\results\\")
    print("\n" + "="*80 + "\n")


def show_config():
    """Display current configuration"""
    from config import Config
    Config.display()


def main():
    parser = argparse.ArgumentParser(
        description='IP102 Pest Classification - Training & Evaluation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --verify        # Verify setup only
  python run.py --train         # Train model only
  python run.py --evaluate      # Evaluate model only
  python run.py --full          # Run complete pipeline (verify + train + evaluate)
  python run.py --config        # Show current configuration
  
For best results, run: python run.py --full
        """
    )
    
    parser.add_argument('--verify', action='store_true', help='Verify setup')
    parser.add_argument('--train', action='store_true', help='Train model')
    parser.add_argument('--evaluate', action='store_true', help='Evaluate model')
    parser.add_argument('--full', action='store_true', help='Run full pipeline')
    parser.add_argument('--config', action='store_true', help='Show configuration')
    
    args = parser.parse_args()
    
    # Print header
    print("\n" + "#"*80)
    print("#" + " "*78 + "#")
    print("#" + " "*20 + "IP102 PEST CLASSIFICATION SYSTEM" + " "*25 + "#")
    print("#" + " "*15 + "State-of-the-Art Deep Learning for Pest Recognition" + " "*14 + "#")
    print("#" + " "*78 + "#")
    print("#"*80 + "\n")
    
    # Execute based on arguments
    if args.config:
        show_config()
    elif args.verify:
        verify_setup()
    elif args.train:
        train_model()
    elif args.evaluate:
        evaluate_model()
    elif args.full:
        full_pipeline()
    else:
        # No arguments - show help and ask user
        parser.print_help()
        print("\n" + "="*80)
        print("QUICK START MENU")
        print("="*80)
        print("\nWhat would you like to do?")
        print("1. Verify setup")
        print("2. Train model")
        print("3. Evaluate model")
        print("4. Run full pipeline (recommended)")
        print("5. Show configuration")
        print("6. Exit")
        
        choice = input("\nEnter your choice (1-6): ").strip()
        
        if choice == '1':
            verify_setup()
        elif choice == '2':
            train_model()
        elif choice == '3':
            evaluate_model()
        elif choice == '4':
            full_pipeline()
        elif choice == '5':
            show_config()
        elif choice == '6':
            print("Exiting...")
            sys.exit(0)
        else:
            print("Invalid choice. Please run again with --help for options.")


if __name__ == "__main__":
    main()
