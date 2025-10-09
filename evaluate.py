"""
Comprehensive Evaluation Script for Pest Classification
Provides detailed analysis of model performance with visualizations and metrics.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchmetrics
from torchmetrics import Accuracy, Precision, Recall, F1Score, ConfusionMatrix

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.metrics import precision_recall_curve, roc_curve, auc
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from tqdm import tqdm

from dataset import create_data_loaders, IP102Dataset
from model import create_model, load_pretrained_weights

class ModelEvaluator:
    """Comprehensive model evaluation with advanced metrics and visualizations"""
    
    def __init__(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        class_names: List[str],
        device: torch.device,
        output_dir: str = "evaluation_results"
    ):
        self.model = model.to(device)
        self.test_loader = test_loader
        self.class_names = class_names
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.num_classes = len(class_names)
        
        # Initialize metrics
        self.accuracy = Accuracy(task='multiclass', num_classes=self.num_classes).to(device)
        self.precision = Precision(task='multiclass', num_classes=self.num_classes, average=None).to(device)
        self.recall = Recall(task='multiclass', num_classes=self.num_classes, average=None).to(device)
        self.f1 = F1Score(task='multiclass', num_classes=self.num_classes, average=None).to(device)
        self.confusion_matrix = ConfusionMatrix(task='multiclass', num_classes=self.num_classes).to(device)
        
        # Storage for predictions and probabilities
        self.all_predictions = []
        self.all_targets = []
        self.all_probabilities = []
        self.all_features = []
    
    def evaluate(self) -> Dict[str, float]:
        """Comprehensive model evaluation"""
        print("Starting comprehensive evaluation...")
        
        self.model.eval()
        total_samples = 0
        correct_predictions = 0
        
        with torch.no_grad():
            for batch_idx, (images, targets) in enumerate(tqdm(self.test_loader, desc="Evaluating")):
                images, targets = images.to(self.device), targets.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                probabilities = F.softmax(outputs, dim=1)
                predictions = torch.argmax(outputs, dim=1)
                
                # Store results
                self.all_predictions.extend(predictions.cpu().numpy())
                self.all_targets.extend(targets.cpu().numpy())
                self.all_probabilities.extend(probabilities.cpu().numpy())
                
                # Update metrics
                self.accuracy.update(predictions, targets)
                self.precision.update(predictions, targets)
                self.recall.update(predictions, targets)
                self.f1.update(predictions, targets)
                self.confusion_matrix.update(predictions, targets)
                
                # Count correct predictions
                correct_predictions += (predictions == targets).sum().item()
                total_samples += targets.size(0)
        
        # Compute final metrics
        final_accuracy = self.accuracy.compute().item()
        per_class_precision = self.precision.compute().cpu().numpy()
        per_class_recall = self.recall.compute().cpu().numpy()
        per_class_f1 = self.f1.compute().cpu().numpy()
        conf_matrix = self.confusion_matrix.compute().cpu().numpy()
        
        # Compute macro averages
        macro_precision = np.mean(per_class_precision)
        macro_recall = np.mean(per_class_recall)
        macro_f1 = np.mean(per_class_f1)
        
        # Compute weighted averages
        class_counts = np.bincount(self.all_targets, minlength=self.num_classes)
        weights = class_counts / np.sum(class_counts)
        weighted_precision = np.average(per_class_precision, weights=weights)
        weighted_recall = np.average(per_class_recall, weights=weights)
        weighted_f1 = np.average(per_class_f1, weights=weights)
        
        results = {
            'accuracy': final_accuracy,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1,
            'weighted_precision': weighted_precision,
            'weighted_recall': weighted_recall,
            'weighted_f1': weighted_f1,
            'per_class_precision': per_class_precision.tolist(),
            'per_class_recall': per_class_recall.tolist(),
            'per_class_f1': per_class_f1.tolist(),
            'confusion_matrix': conf_matrix.tolist(),
            'total_samples': total_samples,
            'correct_predictions': correct_predictions
        }
        
        return results
    
    def plot_confusion_matrix(self, results: Dict, normalize: bool = True):
        """Plot confusion matrix with advanced styling"""
        conf_matrix = np.array(results['confusion_matrix'])
        
        if normalize:
            conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
            title = 'Normalized Confusion Matrix'
            fmt = '.2f'
            values = conf_matrix_norm
        else:
            title = 'Confusion Matrix (Counts)'
            fmt = 'd'
            values = conf_matrix
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(
            values,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Proportion' if normalize else 'Count'}
        )
        plt.title(title, fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12)
        plt.ylabel('True Label', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        filename = 'confusion_matrix_normalized.png' if normalize else 'confusion_matrix_counts.png'
        plt.savefig(self.output_dir / filename, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_per_class_metrics(self, results: Dict):
        """Plot per-class precision, recall, and F1 scores"""
        metrics_df = pd.DataFrame({
            'Class': self.class_names,
            'Precision': results['per_class_precision'],
            'Recall': results['per_class_recall'],
            'F1 Score': results['per_class_f1']
        })
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Precision
        axes[0].bar(range(len(self.class_names)), results['per_class_precision'], color='skyblue')
        axes[0].set_title('Per-Class Precision', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Class')
        axes[0].set_ylabel('Precision')
        axes[0].set_xticks(range(len(self.class_names)))
        axes[0].set_xticklabels(self.class_names, rotation=45, ha='right')
        axes[0].set_ylim(0, 1)
        axes[0].grid(True, alpha=0.3)
        
        # Recall
        axes[1].bar(range(len(self.class_names)), results['per_class_recall'], color='lightcoral')
        axes[1].set_title('Per-Class Recall', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Class')
        axes[1].set_ylabel('Recall')
        axes[1].set_xticks(range(len(self.class_names)))
        axes[1].set_xticklabels(self.class_names, rotation=45, ha='right')
        axes[1].set_ylim(0, 1)
        axes[1].grid(True, alpha=0.3)
        
        # F1 Score
        axes[2].bar(range(len(self.class_names)), results['per_class_f1'], color='lightgreen')
        axes[2].set_title('Per-Class F1 Score', fontsize=14, fontweight='bold')
        axes[2].set_xlabel('Class')
        axes[2].set_ylabel('F1 Score')
        axes[2].set_xticks(range(len(self.class_names)))
        axes[2].set_xticklabels(self.class_names, rotation=45, ha='right')
        axes[2].set_ylim(0, 1)
        axes[2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'per_class_metrics.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Save metrics table
        metrics_df.to_csv(self.output_dir / 'per_class_metrics.csv', index=False)
        print(f"\nPer-Class Metrics:")
        print(metrics_df.round(4))
    
    def plot_roc_curves(self):
        """Plot ROC curves for each class"""
        plt.figure(figsize=(12, 8))
        
        for class_idx in range(self.num_classes):
            # Create binary labels for current class
            y_true_binary = np.array(self.all_targets) == class_idx
            y_scores = np.array(self.all_probabilities)[:, class_idx]
            
            # Compute ROC curve
            fpr, tpr, _ = roc_curve(y_true_binary, y_scores)
            roc_auc = auc(fpr, tpr)
            
            plt.plot(fpr, tpr, linewidth=2, 
                    label=f'{self.class_names[class_idx]} (AUC = {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves for All Classes', fontsize=14, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'roc_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_precision_recall_curves(self):
        """Plot Precision-Recall curves for each class"""
        plt.figure(figsize=(12, 8))
        
        for class_idx in range(self.num_classes):
            # Create binary labels for current class
            y_true_binary = np.array(self.all_targets) == class_idx
            y_scores = np.array(self.all_probabilities)[:, class_idx]
            
            # Compute Precision-Recall curve
            precision, recall, _ = precision_recall_curve(y_true_binary, y_scores)
            pr_auc = auc(recall, precision)
            
            plt.plot(recall, precision, linewidth=2,
                    label=f'{self.class_names[class_idx]} (AUC = {pr_auc:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Precision-Recall Curves for All Classes', fontsize=14, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.output_dir / 'precision_recall_curves.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def create_interactive_dashboard(self, results: Dict):
        """Create interactive dashboard with Plotly"""
        # Create subplots
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('Confusion Matrix', 'Per-Class Metrics', 
                          'Class Distribution', 'Model Performance Summary'),
            specs=[[{"type": "heatmap"}, {"type": "bar"}],
                   [{"type": "pie"}, {"type": "indicator"}]]
        )
        
        # Confusion Matrix
        conf_matrix = np.array(results['confusion_matrix'])
        conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1)[:, np.newaxis]
        
        fig.add_trace(
            go.Heatmap(
                z=conf_matrix_norm,
                x=self.class_names,
                y=self.class_names,
                colorscale='Blues',
                showscale=True
            ),
            row=1, col=1
        )
        
        # Per-Class Metrics
        fig.add_trace(
            go.Bar(
                x=self.class_names,
                y=results['per_class_f1'],
                name='F1 Score',
                marker_color='lightblue'
            ),
            row=1, col=2
        )
        
        # Class Distribution
        class_counts = np.bincount(self.all_targets, minlength=self.num_classes)
        fig.add_trace(
            go.Pie(
                labels=self.class_names,
                values=class_counts,
                name="Class Distribution"
            ),
            row=2, col=1
        )
        
        # Performance Summary
        fig.add_trace(
            go.Indicator(
                mode="gauge+number+delta",
                value=results['accuracy'] * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Accuracy (%)"},
                gauge={
                    'axis': {'range': [None, 100]},
                    'bar': {'color': "darkblue"},
                    'steps': [
                        {'range': [0, 50], 'color': "lightgray"},
                        {'range': [50, 80], 'color': "gray"},
                        {'range': [80, 95], 'color': "lightgreen"},
                        {'range': [95, 100], 'color': "green"}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.75,
                        'value': 99
                    }
                }
            ),
            row=2, col=2
        )
        
        fig.update_layout(
            title_text="Pest Classification Model - Evaluation Dashboard",
            title_x=0.5,
            height=800,
            showlegend=False
        )
        
        # Save interactive dashboard
        fig.write_html(str(self.output_dir / 'evaluation_dashboard.html'))
        fig.show()
    
    def generate_classification_report(self, results: Dict):
        """Generate detailed classification report"""
        # Scikit-learn classification report
        report = classification_report(
            self.all_targets,
            self.all_predictions,
            target_names=self.class_names,
            digits=4,
            output_dict=True
        )
        
        # Convert to DataFrame for better formatting
        report_df = pd.DataFrame(report).transpose()
        
        # Save report
        report_df.to_csv(self.output_dir / 'classification_report.csv')
        
        print("\n" + "="*80)
        print("DETAILED CLASSIFICATION REPORT")
        print("="*80)
        print(f"Overall Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
        print(f"Macro Average Precision: {results['macro_precision']:.4f}")
        print(f"Macro Average Recall: {results['macro_recall']:.4f}")
        print(f"Macro Average F1-Score: {results['macro_f1']:.4f}")
        print(f"Weighted Average Precision: {results['weighted_precision']:.4f}")
        print(f"Weighted Average Recall: {results['weighted_recall']:.4f}")
        print(f"Weighted Average F1-Score: {results['weighted_f1']:.4f}")
        print("\nPer-Class Results:")
        print(report_df.round(4))
        
        return report_df
    
    def analyze_misclassifications(self, top_k: int = 5):
        """Analyze most common misclassifications"""
        conf_matrix = np.array(confusion_matrix(self.all_targets, self.all_predictions))
        
        # Find most common misclassifications (excluding diagonal)
        misclass_matrix = conf_matrix.copy()
        np.fill_diagonal(misclass_matrix, 0)
        
        # Get top misclassifications
        misclass_indices = np.unravel_index(
            np.argsort(misclass_matrix.ravel())[-top_k:], 
            misclass_matrix.shape
        )
        
        print(f"\nTop {top_k} Most Common Misclassifications:")
        print("-" * 60)
        
        for i in range(top_k):
            true_idx = misclass_indices[0][top_k-1-i]
            pred_idx = misclass_indices[1][top_k-1-i]
            count = misclass_matrix[true_idx, pred_idx]
            
            if count > 0:
                true_class = self.class_names[true_idx]
                pred_class = self.class_names[pred_idx]
                print(f"{i+1}. {true_class} → {pred_class}: {count} cases")
    
    def save_results(self, results: Dict):
        """Save all evaluation results"""
        # Save main results
        with open(self.output_dir / 'evaluation_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save predictions
        predictions_df = pd.DataFrame({
            'true_label': self.all_targets,
            'predicted_label': self.all_predictions,
            'true_class': [self.class_names[i] for i in self.all_targets],
            'predicted_class': [self.class_names[i] for i in self.all_predictions],
            'correct': np.array(self.all_targets) == np.array(self.all_predictions)
        })
        
        # Add probability columns
        for i, class_name in enumerate(self.class_names):
            predictions_df[f'prob_{class_name}'] = [prob[i] for prob in self.all_probabilities]
        
        predictions_df.to_csv(self.output_dir / 'predictions.csv', index=False)
        
        print(f"\n✓ Results saved to: {self.output_dir}")

def load_model_from_checkpoint(checkpoint_path: str, model_type: str, num_classes: int, device: torch.device):
    """Load model from checkpoint"""
    # Create model
    model = create_model(model_type=model_type, num_classes=num_classes)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    
    return model

def main():
    """Main evaluation function"""
    parser = argparse.ArgumentParser(description='Evaluate Pest Classification Model')
    parser.add_argument('--data_dir', type=str, default='D:/Thesis-I/Dataset',
                       help='Path to dataset directory')
    parser.add_argument('--model_path', type=str, default='D:/Thesis-I/Dataset/models/best_model.pth',
                       help='Path to trained model checkpoint')
    parser.add_argument('--model_type', type=str, default='efficientnetv2',
                       choices=['efficientnetv2', 'convnext', 'swin'],
                       help='Model architecture type')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for evaluation')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Output directory for evaluation results')
    
    args = parser.parse_args()
    
    # Check CUDA availability
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print(f"Loading test data from: {args.data_dir}")
    _, _, test_loader = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=4,
        image_size=224,
        num_classes=10
    )
    
    # Get class names
    dataset = IP102Dataset(data_dir=args.data_dir, split='test', num_classes=10)
    class_names = dataset.class_names
    
    # Load model
    print(f"Loading model from: {args.model_path}")
    model = load_model_from_checkpoint(args.model_path, args.model_type, 10, device)
    
    # Create evaluator
    evaluator = ModelEvaluator(model, test_loader, class_names, device, args.output_dir)
    
    # Run evaluation
    results = evaluator.evaluate()
    
    # Generate visualizations and reports
    print("\nGenerating evaluation visualizations...")
    evaluator.plot_confusion_matrix(results, normalize=True)
    evaluator.plot_confusion_matrix(results, normalize=False)
    evaluator.plot_per_class_metrics(results)
    evaluator.plot_roc_curves()
    evaluator.plot_precision_recall_curves()
    evaluator.create_interactive_dashboard(results)
    
    # Generate reports
    evaluator.generate_classification_report(results)
    evaluator.analyze_misclassifications()
    
    # Save results
    evaluator.save_results(results)
    
    # Final summary
    print("\n" + "="*80)
    print("EVALUATION SUMMARY")
    print("="*80)
    print(f"✓ Model: {args.model_type}")
    print(f"✓ Test samples: {results['total_samples']}")
    print(f"✓ Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"✓ Precision (macro): {results['macro_precision']:.4f}")
    print(f"✓ Recall (macro): {results['macro_recall']:.4f}")
    print(f"✓ F1-Score (macro): {results['macro_f1']:.4f}")
    
    if results['accuracy'] >= 0.99:
        print("🎉 EXCELLENT: Model achieved >99% accuracy!")
    elif results['accuracy'] >= 0.95:
        print("👍 GOOD: Model achieved >95% accuracy")
    else:
        print("📈 Model performance could be improved")
    
    print(f"✓ All results saved to: {args.output_dir}")

if __name__ == "__main__":
    main()