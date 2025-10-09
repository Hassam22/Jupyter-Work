"""
Evaluation Script for IP102 Pest Classification

Features:
- Comprehensive metrics (Accuracy, Precision, Recall, F1-Score)
- Confusion Matrix visualization
- Per-class performance analysis
- Test-Time Augmentation (TTA) option
- Model inference utilities
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    confusion_matrix,
    classification_report
)

from dataset import create_dataloaders
from model import create_model
from utils import load_checkpoint


class Evaluator:
    """
    Comprehensive Model Evaluation
    """
    
    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        device: str,
        num_classes: int = 10
    ):
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.num_classes = num_classes
        
        self.model.eval()
    
    @torch.no_grad()
    def predict(self, use_tta: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate predictions on test set
        
        Args:
            use_tta: Whether to use Test-Time Augmentation
        
        Returns:
            Tuple of (predictions, ground_truth)
        """
        all_preds = []
        all_labels = []
        
        pbar = tqdm(self.test_loader, desc='Evaluating')
        
        for inputs, labels in pbar:
            inputs = inputs.to(self.device)
            
            # Forward pass
            outputs = self.model(inputs)
            
            # TTA: Average predictions from flipped images
            if use_tta:
                outputs_flipped = self.model(torch.flip(inputs, dims=[3]))
                outputs = (outputs + outputs_flipped) / 2
            
            _, preds = outputs.max(1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
        
        return np.array(all_preds), np.array(all_labels)
    
    def calculate_metrics(
        self, 
        predictions: np.ndarray, 
        ground_truth: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate comprehensive evaluation metrics
        
        Args:
            predictions: Predicted labels
            ground_truth: True labels
        
        Returns:
            Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(ground_truth, predictions) * 100,
            'precision_macro': precision_score(ground_truth, predictions, average='macro', zero_division=0) * 100,
            'precision_weighted': precision_score(ground_truth, predictions, average='weighted', zero_division=0) * 100,
            'recall_macro': recall_score(ground_truth, predictions, average='macro', zero_division=0) * 100,
            'recall_weighted': recall_score(ground_truth, predictions, average='weighted', zero_division=0) * 100,
            'f1_macro': f1_score(ground_truth, predictions, average='macro', zero_division=0) * 100,
            'f1_weighted': f1_score(ground_truth, predictions, average='weighted', zero_division=0) * 100
        }
        
        return metrics
    
    def plot_confusion_matrix(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray,
        save_path: Path,
        class_names: List[str] = None
    ):
        """
        Plot and save confusion matrix
        
        Args:
            predictions: Predicted labels
            ground_truth: True labels
            save_path: Path to save the plot
            class_names: List of class names (optional)
        """
        # Calculate confusion matrix
        cm = confusion_matrix(ground_truth, predictions)
        
        # Normalize
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Create figure with two subplots
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))
        
        # Plot raw counts
        sns.heatmap(
            cm, 
            annot=True, 
            fmt='d', 
            cmap='Blues', 
            ax=axes[0],
            cbar_kws={'label': 'Count'},
            xticklabels=class_names if class_names else range(self.num_classes),
            yticklabels=class_names if class_names else range(self.num_classes)
        )
        axes[0].set_title('Confusion Matrix (Counts)', fontsize=16, fontweight='bold')
        axes[0].set_xlabel('Predicted Label', fontsize=12)
        axes[0].set_ylabel('True Label', fontsize=12)
        
        # Plot normalized
        sns.heatmap(
            cm_normalized, 
            annot=True, 
            fmt='.2%', 
            cmap='Greens', 
            ax=axes[1],
            cbar_kws={'label': 'Percentage'},
            xticklabels=class_names if class_names else range(self.num_classes),
            yticklabels=class_names if class_names else range(self.num_classes)
        )
        axes[1].set_title('Confusion Matrix (Normalized)', fontsize=16, fontweight='bold')
        axes[1].set_xlabel('Predicted Label', fontsize=12)
        axes[1].set_ylabel('True Label', fontsize=12)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Confusion matrix saved to: {save_path}")
    
    def plot_per_class_metrics(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray,
        save_path: Path,
        class_names: List[str] = None
    ):
        """
        Plot per-class performance metrics
        
        Args:
            predictions: Predicted labels
            ground_truth: True labels
            save_path: Path to save the plot
            class_names: List of class names (optional)
        """
        # Calculate per-class metrics
        precision = precision_score(ground_truth, predictions, average=None, zero_division=0) * 100
        recall = recall_score(ground_truth, predictions, average=None, zero_division=0) * 100
        f1 = f1_score(ground_truth, predictions, average=None, zero_division=0) * 100
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 6))
        
        x = np.arange(self.num_classes)
        width = 0.25
        
        ax.bar(x - width, precision, width, label='Precision', alpha=0.8)
        ax.bar(x, recall, width, label='Recall', alpha=0.8)
        ax.bar(x + width, f1, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Class', fontsize=12)
        ax.set_ylabel('Score (%)', fontsize=12)
        ax.set_title('Per-Class Performance Metrics', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(class_names if class_names else [f'Class {i}' for i in range(self.num_classes)])
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 105])
        
        # Add value labels on bars
        for i, (p, r, f) in enumerate(zip(precision, recall, f1)):
            ax.text(i - width, p + 1, f'{p:.1f}', ha='center', va='bottom', fontsize=8)
            ax.text(i, r + 1, f'{r:.1f}', ha='center', va='bottom', fontsize=8)
            ax.text(i + width, f + 1, f'{f:.1f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Per-class metrics saved to: {save_path}")
    
    def print_classification_report(
        self,
        predictions: np.ndarray,
        ground_truth: np.ndarray,
        class_names: List[str] = None
    ):
        """
        Print detailed classification report
        
        Args:
            predictions: Predicted labels
            ground_truth: True labels
            class_names: List of class names (optional)
        """
        target_names = class_names if class_names else [f'Class {i}' for i in range(self.num_classes)]
        
        print("\n" + "="*80)
        print("CLASSIFICATION REPORT")
        print("="*80)
        print(classification_report(
            ground_truth, 
            predictions, 
            target_names=target_names,
            digits=4
        ))
    
    def evaluate(
        self,
        save_dir: Path,
        use_tta: bool = False,
        class_names: List[str] = None
    ) -> Dict[str, float]:
        """
        Complete evaluation pipeline
        
        Args:
            save_dir: Directory to save results
            use_tta: Whether to use Test-Time Augmentation
            class_names: List of class names (optional)
        
        Returns:
            Dictionary of metrics
        """
        print("\n" + "="*80)
        print("EVALUATION STARTING")
        print("="*80)
        
        # Get predictions
        predictions, ground_truth = self.predict(use_tta=use_tta)
        
        # Calculate metrics
        metrics = self.calculate_metrics(predictions, ground_truth)
        
        # Print metrics
        print("\n" + "="*80)
        print("FINAL EVALUATION METRICS")
        print("="*80)
        print(f"Accuracy:           {metrics['accuracy']:.2f}%")
        print(f"Precision (Macro):  {metrics['precision_macro']:.2f}%")
        print(f"Precision (Weighted): {metrics['precision_weighted']:.2f}%")
        print(f"Recall (Macro):     {metrics['recall_macro']:.2f}%")
        print(f"Recall (Weighted):  {metrics['recall_weighted']:.2f}%")
        print(f"F1-Score (Macro):   {metrics['f1_macro']:.2f}%")
        print(f"F1-Score (Weighted): {metrics['f1_weighted']:.2f}%")
        print("="*80)
        
        # Print classification report
        self.print_classification_report(predictions, ground_truth, class_names)
        
        # Plot confusion matrix
        cm_path = save_dir / 'confusion_matrix.png'
        self.plot_confusion_matrix(predictions, ground_truth, cm_path, class_names)
        
        # Plot per-class metrics
        pcm_path = save_dir / 'per_class_metrics.png'
        self.plot_per_class_metrics(predictions, ground_truth, pcm_path, class_names)
        
        print(f"\n✅ Evaluation complete! Results saved to: {save_dir}")
        
        return metrics


def load_class_names(data_root: str, num_classes: int = 10) -> List[str]:
    """
    Load class names from classes.txt file
    
    Args:
        data_root: Root directory of dataset
        num_classes: Number of classes to load
    
    Returns:
        List of class names
    """
    classes_file = Path(data_root) / 'classes.txt'
    
    if classes_file.exists():
        with open(classes_file, 'r') as f:
            all_classes = [line.strip() for line in f.readlines()]
        return all_classes[:num_classes]
    else:
        return [f'Class {i}' for i in range(num_classes)]


def main():
    """Main evaluation function"""
    
    # Configuration
    config = {
        'data_root': r'D:\Thesis-I\Dataset',
        'model_path': r'D:\Thesis-I\Dataset\models\best_model.pth',
        'num_classes': 10,
        'img_size': 224,
        'batch_size': 32,
        'num_workers': 4,
        'model_name': 'tf_efficientnetv2_s',
        'use_tta': False,  # Set to True for Test-Time Augmentation
        'results_dir': Path(r'D:\Thesis-I\Dataset\results')
    }
    
    # Create results directory
    config['results_dir'].mkdir(parents=True, exist_ok=True)
    
    # Setup device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load class names
    class_names = load_class_names(config['data_root'], config['num_classes'])
    print(f"Classes: {class_names}")
    
    # Create dataloaders
    print("\n" + "="*80)
    print("Loading Dataset...")
    print("="*80)
    
    _, _, test_loader = create_dataloaders(
        root_dir=config['data_root'],
        batch_size=config['batch_size'],
        num_workers=config['num_workers'],
        img_size=config['img_size'],
        num_classes=config['num_classes']
    )
    
    # Load model
    print("\n" + "="*80)
    print("Loading Model...")
    print("="*80)
    
    model = create_model(
        num_classes=config['num_classes'],
        model_name=config['model_name'],
        pretrained=False,  # We're loading trained weights
        device=device
    )
    
    # Load checkpoint
    checkpoint = load_checkpoint(config['model_path'], model, device=device)
    print(f"✓ Loaded checkpoint from epoch {checkpoint['epoch']} with val_acc: {checkpoint['val_acc']:.2f}%")
    
    # Create evaluator
    evaluator = Evaluator(
        model=model,
        test_loader=test_loader,
        device=device,
        num_classes=config['num_classes']
    )
    
    # Evaluate
    metrics = evaluator.evaluate(
        save_dir=config['results_dir'],
        use_tta=config['use_tta'],
        class_names=class_names
    )
    
    # Save metrics to file
    metrics_file = config['results_dir'] / 'metrics.txt'
    with open(metrics_file, 'w') as f:
        f.write("FINAL EVALUATION METRICS\n")
        f.write("="*50 + "\n")
        for key, value in metrics.items():
            f.write(f"{key}: {value:.4f}%\n")
    
    print(f"\n✅ Metrics saved to: {metrics_file}")


if __name__ == "__main__":
    main()
