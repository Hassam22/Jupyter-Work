#!/usr/bin/env python3
"""
Comprehensive Evaluation Module for Pest Image Classification
Provides detailed metrics, visualizations, and model analysis
"""

import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report
)
from sklearn.metrics import roc_curve, auc
from torch.utils.data import DataLoader
from tqdm import tqdm
import pandas as pd

from dataset import create_data_loaders, IP102PestDataset
from model import create_model, count_parameters

class PestEvaluator:
    """Comprehensive evaluator for pest classification models"""
    
    def __init__(self, model: torch.nn.Module, device: torch.device, class_names: List[str]):
        self.model = model
        self.device = device
        self.class_names = class_names
        self.num_classes = len(class_names)
        
        # Move model to device and set to eval mode
        self.model = self.model.to(device)
        self.model.eval()
    
    def evaluate_model(self, data_loader: DataLoader) -> Dict[str, Any]:
        """
        Comprehensive model evaluation
        
        Args:
            data_loader: DataLoader for evaluation
            
        Returns:
            Dictionary containing all evaluation metrics
        """
        print("Evaluating model...")
        
        all_predictions = []
        all_labels = []
        all_probabilities = []
        all_losses = []
        
        criterion = torch.nn.CrossEntropyLoss()
        
        with torch.no_grad():
            for images, labels in tqdm(data_loader, desc="Evaluating"):
                images, labels = images.to(self.device), labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                probabilities = torch.softmax(outputs, dim=1)
                predictions = torch.argmax(outputs, dim=1)
                loss = criterion(outputs, labels)
                
                # Store results
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                all_losses.append(loss.item())
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        all_probabilities = np.array(all_probabilities)
        avg_loss = np.mean(all_losses)
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_predictions)
        precision, recall, f1, support = precision_recall_fscore_support(
            all_labels, all_predictions, average='weighted', zero_division=0
        )
        
        # Per-class metrics
        precision_per_class, recall_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
            all_labels, all_predictions, average=None, zero_division=0
        )
        
        # Confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        # Classification report
        class_report = classification_report(
            all_labels, all_predictions,
            target_names=self.class_names,
            output_dict=True
        )
        
        # ROC curves and AUC
        roc_auc_scores = self._calculate_roc_auc(all_labels, all_probabilities)
        
        # Top-k accuracy
        top3_accuracy = self._calculate_top_k_accuracy(all_labels, all_probabilities, k=3)
        top5_accuracy = self._calculate_top_k_accuracy(all_labels, all_probabilities, k=5)
        
        # Create results dictionary
        results = {
            'overall': {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'loss': avg_loss,
                'top3_accuracy': top3_accuracy,
                'top5_accuracy': top5_accuracy
            },
            'per_class': {
                'precision': precision_per_class.tolist(),
                'recall': recall_per_class.tolist(),
                'f1_score': f1_per_class.tolist(),
                'support': support_per_class.tolist()
            },
            'confusion_matrix': cm.tolist(),
            'classification_report': class_report,
            'roc_auc_scores': roc_auc_scores,
            'predictions': all_predictions.tolist(),
            'labels': all_labels.tolist(),
            'probabilities': all_probabilities.tolist()
        }
        
        return results
    
    def _calculate_roc_auc(self, labels: np.ndarray, probabilities: np.ndarray) -> Dict[str, float]:
        """Calculate ROC AUC scores for each class"""
        roc_auc_scores = {}
        
        for i, class_name in enumerate(self.class_names):
            if i < probabilities.shape[1]:
                fpr, tpr, _ = roc_curve(labels == i, probabilities[:, i])
                roc_auc_scores[class_name] = auc(fpr, tpr)
        
        return roc_auc_scores
    
    def _calculate_top_k_accuracy(self, labels: np.ndarray, probabilities: np.ndarray, k: int) -> float:
        """Calculate top-k accuracy"""
        top_k_predictions = np.argsort(probabilities, axis=1)[:, -k:]
        correct = 0
        for i, label in enumerate(labels):
            if label in top_k_predictions[i]:
                correct += 1
        return correct / len(labels)
    
    def plot_confusion_matrix(self, cm: np.ndarray, save_path: Optional[str] = None) -> None:
        """Plot confusion matrix"""
        plt.figure(figsize=(12, 10))
        
        # Normalize confusion matrix
        cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        
        # Create heatmap
        sns.heatmap(
            cm_normalized,
            annot=True,
            fmt='.2f',
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cbar_kws={'label': 'Normalized Count'}
        )
        
        plt.title('Confusion Matrix (Normalized)', fontsize=16, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=14)
        plt.ylabel('True Label', fontsize=14)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def plot_roc_curves(self, labels: np.ndarray, probabilities: np.ndarray, save_path: Optional[str] = None) -> None:
        """Plot ROC curves for all classes"""
        plt.figure(figsize=(12, 8))
        
        for i, class_name in enumerate(self.class_names):
            if i < probabilities.shape[1]:
                fpr, tpr, _ = roc_curve(labels == i, probabilities[:, i])
                roc_auc = auc(fpr, tpr)
                plt.plot(fpr, tpr, label=f'{class_name} (AUC = {roc_auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves for All Classes', fontsize=16, fontweight='bold')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to {save_path}")
        
        plt.show()
    
    def plot_class_performance(self, results: Dict[str, Any], save_path: Optional[str] = None) -> None:
        """Plot per-class performance metrics"""
        precision = results['per_class']['precision']
        recall = results['per_class']['recall']
        f1_score = results['per_class']['f1_score']
        
        # Create DataFrame
        df = pd.DataFrame({
            'Class': self.class_names,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1_score
        })
        
        # Melt for plotting
        df_melted = df.melt(id_vars=['Class'], var_name='Metric', value_name='Score')
        
        # Create plot
        plt.figure(figsize=(14, 8))
        sns.barplot(data=df_melted, x='Class', y='Score', hue='Metric')
        plt.title('Per-Class Performance Metrics', fontsize=16, fontweight='bold')
        plt.xlabel('Class', fontsize=12)
        plt.ylabel('Score', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='Metric', bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Class performance plot saved to {save_path}")
        
        plt.show()
    
    def plot_prediction_samples(
        self,
        data_loader: DataLoader,
        num_samples: int = 16,
        save_path: Optional[str] = None
    ) -> None:
        """Plot sample predictions with confidence scores"""
        self.model.eval()
        
        # Get a batch of samples
        images, labels = next(iter(data_loader))
        images = images[:num_samples]
        labels = labels[:num_samples]
        
        # Move to device
        images = images.to(self.device)
        
        # Get predictions
        with torch.no_grad():
            outputs = self.model(images)
            probabilities = torch.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)
            confidences = torch.max(probabilities, dim=1)[0]
        
        # Move back to CPU for plotting
        images = images.cpu()
        labels = labels.cpu()
        predictions = predictions.cpu()
        confidences = confidences.cpu()
        
        # Create subplot
        fig, axes = plt.subplots(4, 4, figsize=(16, 16))
        axes = axes.ravel()
        
        for i in range(min(num_samples, len(images))):
            # Denormalize image
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            image = images[i] * std + mean
            image = torch.clamp(image, 0, 1)
            image = image.permute(1, 2, 0).numpy()
            
            # Plot image
            axes[i].imshow(image)
            
            # Set title with prediction info
            true_label = self.class_names[labels[i]]
            pred_label = self.class_names[predictions[i]]
            confidence = confidences[i].item()
            
            color = 'green' if labels[i] == predictions[i] else 'red'
            axes[i].set_title(
                f'True: {true_label}\nPred: {pred_label}\nConf: {confidence:.3f}',
                color=color,
                fontsize=10
            )
            axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(num_samples, len(axes)):
            axes[i].axis('off')
        
        plt.suptitle('Sample Predictions (Green=Correct, Red=Incorrect)', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Prediction samples saved to {save_path}")
        
        plt.show()
    
    def generate_report(self, results: Dict[str, Any], save_path: Optional[str] = None) -> str:
        """Generate comprehensive evaluation report"""
        report = []
        report.append("=" * 80)
        report.append("PEST CLASSIFICATION MODEL EVALUATION REPORT")
        report.append("=" * 80)
        report.append("")
        
        # Overall metrics
        overall = results['overall']
        report.append("OVERALL PERFORMANCE:")
        report.append(f"  Accuracy:     {overall['accuracy']:.4f} ({overall['accuracy']*100:.2f}%)")
        report.append(f"  Precision:    {overall['precision']:.4f}")
        report.append(f"  Recall:       {overall['recall']:.4f}")
        report.append(f"  F1-Score:     {overall['f1_score']:.4f}")
        report.append(f"  Top-3 Acc:    {overall['top3_accuracy']:.4f} ({overall['top3_accuracy']*100:.2f}%)")
        report.append(f"  Top-5 Acc:    {overall['top5_accuracy']:.4f} ({overall['top5_accuracy']*100:.2f}%)")
        report.append(f"  Loss:         {overall['loss']:.4f}")
        report.append("")
        
        # Per-class metrics
        report.append("PER-CLASS PERFORMANCE:")
        report.append("-" * 60)
        report.append(f"{'Class':<20} {'Precision':<10} {'Recall':<10} {'F1-Score':<10} {'Support':<10}")
        report.append("-" * 60)
        
        for i, class_name in enumerate(self.class_names):
            precision = results['per_class']['precision'][i]
            recall = results['per_class']['recall'][i]
            f1 = results['per_class']['f1_score'][i]
            support = results['per_class']['support'][i]
            
            report.append(f"{class_name:<20} {precision:<10.4f} {recall:<10.4f} {f1:<10.4f} {support:<10}")
        
        report.append("")
        
        # ROC AUC scores
        report.append("ROC AUC SCORES:")
        report.append("-" * 40)
        for class_name, auc_score in results['roc_auc_scores'].items():
            report.append(f"{class_name:<20} {auc_score:.4f}")
        
        report.append("")
        report.append("=" * 80)
        
        report_text = "\n".join(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report_text)
            print(f"Evaluation report saved to {save_path}")
        
        return report_text


def plot_training_curves(history: Dict[str, List[float]], save_path: Optional[str] = None) -> None:
    """Plot training curves"""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss curves
    axes[0, 0].plot(history['train_loss'], label='Train Loss', color='blue')
    axes[0, 0].plot(history['val_loss'], label='Val Loss', color='red')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Accuracy curves
    axes[0, 1].plot(history['train_acc'], label='Train Acc', color='blue')
    axes[0, 1].plot(history['val_acc'], label='Val Acc', color='red')
    axes[0, 1].set_title('Training and Validation Accuracy')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Learning rate curve
    axes[1, 0].plot(history['lr'], label='Learning Rate', color='green')
    axes[1, 0].set_title('Learning Rate Schedule')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')
    
    # Accuracy difference
    acc_diff = [val - train for val, train in zip(history['val_acc'], history['train_acc'])]
    axes[1, 1].plot(acc_diff, label='Val - Train Acc', color='purple')
    axes[1, 1].set_title('Validation - Training Accuracy')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy Difference (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training curves saved to {save_path}")
    
    plt.show()


def evaluate_model(
    model: torch.nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    class_names: List[str],
    save_plots: bool = True,
    output_dir: str = "evaluation_results"
) -> Dict[str, Any]:
    """
    Comprehensive model evaluation with visualizations
    
    Args:
        model: Trained model
        data_loader: DataLoader for evaluation
        device: Device to run evaluation on
        class_names: List of class names
        save_plots: Whether to save plots
        output_dir: Directory to save results
    
    Returns:
        Dictionary containing evaluation results
    """
    # Create output directory
    if save_plots:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Create evaluator
    evaluator = PestEvaluator(model, device, class_names)
    
    # Evaluate model
    results = evaluator.evaluate_model(data_loader)
    
    # Print overall results
    overall = results['overall']
    print(f"\n{'='*60}")
    print("EVALUATION RESULTS")
    print(f"{'='*60}")
    print(f"Accuracy:     {overall['accuracy']:.4f} ({overall['accuracy']*100:.2f}%)")
    print(f"Precision:    {overall['precision']:.4f}")
    print(f"Recall:       {overall['recall']:.4f}")
    print(f"F1-Score:     {overall['f1_score']:.4f}")
    print(f"Top-3 Acc:    {overall['top3_accuracy']:.4f} ({overall['top3_accuracy']*100:.2f}%)")
    print(f"Top-5 Acc:    {overall['top5_accuracy']:.4f} ({overall['top5_accuracy']*100:.2f}%)")
    print(f"Loss:         {overall['loss']:.4f}")
    print(f"{'='*60}")
    
    if save_plots:
        # Plot confusion matrix
        cm = np.array(results['confusion_matrix'])
        evaluator.plot_confusion_matrix(cm, save_path=os.path.join(output_dir, 'confusion_matrix.png'))
        
        # Plot ROC curves
        labels = np.array(results['labels'])
        probabilities = np.array(results['probabilities'])
        evaluator.plot_roc_curves(labels, probabilities, save_path=os.path.join(output_dir, 'roc_curves.png'))
        
        # Plot class performance
        evaluator.plot_class_performance(results, save_path=os.path.join(output_dir, 'class_performance.png'))
        
        # Plot sample predictions
        evaluator.plot_prediction_samples(data_loader, save_path=os.path.join(output_dir, 'sample_predictions.png'))
        
        # Generate and save report
        report = evaluator.generate_report(results, save_path=os.path.join(output_dir, 'evaluation_report.txt'))
        print(f"\nEvaluation report:\n{report}")
        
        # Save results as JSON
        with open(os.path.join(output_dir, 'evaluation_results.json'), 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nDetailed results saved to {output_dir}/evaluation_results.json")
    
    return results


def main():
    """Main evaluation function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate Pest Classification Model')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--data_dir', type=str, default=r'D:\Thesis-I\Dataset',
                       help='Path to dataset directory')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for evaluation')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loader workers')
    parser.add_argument('--image_size', type=int, default=224,
                       help='Input image size')
    parser.add_argument('--first_n_classes', type=int, default=10,
                       help='Number of classes to use')
    parser.add_argument('--output_dir', type=str, default='evaluation_results',
                       help='Directory to save evaluation results')
    
    args = parser.parse_args()
    
    # Check device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load model
    print("Loading model...")
    checkpoint = torch.load(args.model_path, map_location=device)
    
    # Create model
    model = create_model(
        model_name=checkpoint.get('config', {}).get('model_name', 'efficientnetv2_s'),
        num_classes=args.first_n_classes,
        pretrained=False
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create data loaders
    print("Loading dataset...")
    _, _, test_loader, train_dataset = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=args.image_size,
        first_n_classes=args.first_n_classes,
        train_augment=False
    )
    
    # Evaluate model
    results = evaluate_model(
        model=model,
        data_loader=test_loader,
        device=device,
        class_names=train_dataset.class_names,
        save_plots=True,
        output_dir=args.output_dir
    )
    
    return results


if __name__ == "__main__":
    main()