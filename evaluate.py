"""
Comprehensive Evaluation Script for IP102 Model
Includes detailed metrics, confusion matrix, and performance analysis
"""

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from sklearn.preprocessing import label_binarize
import os
from tqdm import tqdm
from typing import Dict, List, Tuple
import json

from model import create_model
from dataset import create_dataloaders, TestTimeAugmentation
from config import Config


class Evaluator:
    """
    Comprehensive model evaluator
    """
    def __init__(self, 
                 model: nn.Module,
                 config: Config,
                 test_loader,
                 device: torch.device):
        self.model = model
        self.config = config
        self.test_loader = test_loader
        self.device = device
        
        # Create output directory
        self.output_dir = './evaluation_results'
        os.makedirs(self.output_dir, exist_ok=True)
    
    @torch.no_grad()
    def evaluate_basic(self) -> Dict[str, float]:
        """Basic evaluation metrics"""
        self.model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        print("Running basic evaluation...")
        for images, labels in tqdm(self.test_loader):
            images = images.to(self.device)
            
            outputs = self.model(images)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds) * 100
        precision = precision_score(all_labels, all_preds, average='macro') * 100
        recall = recall_score(all_labels, all_preds, average='macro') * 100
        f1 = f1_score(all_labels, all_preds, average='macro') * 100
        
        # Per-class metrics
        precision_per_class = precision_score(all_labels, all_preds, average=None) * 100
        recall_per_class = recall_score(all_labels, all_preds, average=None) * 100
        f1_per_class = f1_score(all_labels, all_preds, average=None) * 100
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'per_class_precision': precision_per_class.tolist(),
            'per_class_recall': recall_per_class.tolist(),
            'per_class_f1': f1_per_class.tolist(),
            'predictions': all_preds.tolist(),
            'labels': all_labels.tolist(),
            'probabilities': all_probs.tolist()
        }
        
        return metrics
    
    @torch.no_grad()
    def evaluate_with_tta(self) -> Dict[str, float]:
        """Evaluation with Test Time Augmentation"""
        self.model.eval()
        
        tta = TestTimeAugmentation(
            img_size=self.config.IMG_SIZE,
            scales=self.config.TTA_SCALES if self.config.TTA_ENABLE else [1.0],
            use_flips=self.config.TTA_FLIPS if self.config.TTA_ENABLE else False
        )
        
        all_preds = []
        all_labels = []
        
        print("Running evaluation with TTA...")
        for images, labels in tqdm(self.test_loader):
            batch_preds = []
            
            for img in images:
                # Get TTA versions
                img_pil = transforms.ToPILImage()(img)
                tta_images = tta(img_pil)
                
                # Predict on all TTA versions
                tta_outputs = []
                for tta_img in tta_images:
                    tta_img = tta_img.unsqueeze(0).to(self.device)
                    output = self.model(tta_img)
                    tta_outputs.append(torch.softmax(output, dim=1))
                
                # Average predictions
                avg_output = torch.stack(tta_outputs).mean(0)
                _, pred = avg_output.max(1)
                batch_preds.append(pred.item())
            
            all_preds.extend(batch_preds)
            all_labels.extend(labels.numpy())
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # Calculate metrics
        accuracy = accuracy_score(all_labels, all_preds) * 100
        precision = precision_score(all_labels, all_preds, average='macro') * 100
        recall = recall_score(all_labels, all_preds, average='macro') * 100
        f1 = f1_score(all_labels, all_preds, average='macro') * 100
        
        metrics = {
            'accuracy_tta': accuracy,
            'precision_tta': precision,
            'recall_tta': recall,
            'f1_score_tta': f1
        }
        
        return metrics
    
    def plot_confusion_matrix(self, labels: np.ndarray, preds: np.ndarray):
        """Plot confusion matrix"""
        cm = confusion_matrix(labels, preds)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=range(self.config.NUM_CLASSES),
                   yticklabels=range(self.config.NUM_CLASSES))
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, 'confusion_matrix.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Confusion matrix saved to {save_path}")
    
    def plot_roc_curves(self, labels: np.ndarray, probs: np.ndarray):
        """Plot ROC curves for each class"""
        # Binarize labels
        labels_bin = label_binarize(labels, classes=range(self.config.NUM_CLASSES))
        
        plt.figure(figsize=(10, 8))
        
        for i in range(self.config.NUM_CLASSES):
            fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
            auc = roc_auc_score(labels_bin[:, i], probs[:, i])
            plt.plot(fpr, tpr, label=f'Class {i} (AUC = {auc:.3f})', linewidth=2)
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random', linewidth=2)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curves', fontsize=16, fontweight='bold')
        plt.legend(loc='lower right', fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, 'roc_curves.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"ROC curves saved to {save_path}")
    
    def plot_per_class_metrics(self, metrics: Dict):
        """Plot per-class performance metrics"""
        classes = list(range(self.config.NUM_CLASSES))
        precision = metrics['per_class_precision']
        recall = metrics['per_class_recall']
        f1 = metrics['per_class_f1']
        
        x = np.arange(len(classes))
        width = 0.25
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.bar(x - width, precision, width, label='Precision', color='steelblue')
        ax.bar(x, recall, width, label='Recall', color='darkorange')
        ax.bar(x + width, f1, width, label='F1-Score', color='green')
        
        ax.set_xlabel('Class', fontsize=12)
        ax.set_ylabel('Score (%)', fontsize=12)
        ax.set_title('Per-Class Performance Metrics', fontsize=16, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(classes)
        ax.legend(fontsize=10)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        save_path = os.path.join(self.output_dir, 'per_class_metrics.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Per-class metrics plot saved to {save_path}")
    
    def analyze_errors(self, labels: np.ndarray, preds: np.ndarray, probs: np.ndarray):
        """Analyze prediction errors"""
        errors = labels != preds
        error_indices = np.where(errors)[0]
        
        if len(error_indices) == 0:
            print("No errors found - perfect prediction!")
            return
        
        # Analyze error types
        error_analysis = {
            'total_errors': len(error_indices),
            'error_rate': len(error_indices) / len(labels) * 100,
            'confused_pairs': {}
        }
        
        # Find most common confusion pairs
        for idx in error_indices:
            true_label = labels[idx]
            pred_label = preds[idx]
            pair = f"{true_label}->{pred_label}"
            
            if pair not in error_analysis['confused_pairs']:
                error_analysis['confused_pairs'][pair] = {
                    'count': 0,
                    'avg_confidence': 0.0,
                    'confidences': []
                }
            
            error_analysis['confused_pairs'][pair]['count'] += 1
            confidence = probs[idx][pred_label]
            error_analysis['confused_pairs'][pair]['confidences'].append(confidence)
        
        # Calculate average confidences
        for pair in error_analysis['confused_pairs']:
            confidences = error_analysis['confused_pairs'][pair]['confidences']
            error_analysis['confused_pairs'][pair]['avg_confidence'] = np.mean(confidences)
            del error_analysis['confused_pairs'][pair]['confidences']  # Remove to save space
        
        # Sort by count
        sorted_pairs = sorted(error_analysis['confused_pairs'].items(), 
                            key=lambda x: x[1]['count'], reverse=True)
        
        print("\n" + "="*50)
        print("Error Analysis")
        print("="*50)
        print(f"Total Errors: {error_analysis['total_errors']}")
        print(f"Error Rate: {error_analysis['error_rate']:.2f}%")
        print("\nMost Common Confusions:")
        for pair, info in sorted_pairs[:5]:
            print(f"  {pair}: {info['count']} errors (avg confidence: {info['avg_confidence']:.3f})")
        
        # Save analysis
        with open(os.path.join(self.output_dir, 'error_analysis.json'), 'w') as f:
            json.dump(error_analysis, f, indent=4)
    
    def generate_classification_report(self, labels: np.ndarray, preds: np.ndarray):
        """Generate detailed classification report"""
        report = classification_report(
            labels, preds,
            target_names=[f'Class {i}' for i in range(self.config.NUM_CLASSES)],
            digits=4
        )
        
        print("\n" + "="*50)
        print("Classification Report")
        print("="*50)
        print(report)
        
        # Save report
        with open(os.path.join(self.output_dir, 'classification_report.txt'), 'w') as f:
            f.write(report)
    
    def evaluate_comprehensive(self) -> Dict:
        """Run comprehensive evaluation"""
        print("\n" + "="*70)
        print("COMPREHENSIVE MODEL EVALUATION")
        print("="*70 + "\n")
        
        # Basic evaluation
        metrics = self.evaluate_basic()
        
        print("\n" + "="*50)
        print("Overall Performance Metrics")
        print("="*50)
        print(f"Accuracy:  {metrics['accuracy']:.2f}%")
        print(f"Precision: {metrics['precision']:.2f}%")
        print(f"Recall:    {metrics['recall']:.2f}%")
        print(f"F1-Score:  {metrics['f1_score']:.2f}%")
        
        # TTA evaluation (if enabled)
        if self.config.TTA_ENABLE:
            tta_metrics = self.evaluate_with_tta()
            metrics.update(tta_metrics)
            
            print("\n" + "="*50)
            print("Performance with Test Time Augmentation")
            print("="*50)
            print(f"Accuracy:  {tta_metrics['accuracy_tta']:.2f}%")
            print(f"Precision: {tta_metrics['precision_tta']:.2f}%")
            print(f"Recall:    {tta_metrics['recall_tta']:.2f}%")
            print(f"F1-Score:  {tta_metrics['f1_score_tta']:.2f}%")
        
        # Convert to numpy for analysis
        labels = np.array(metrics['labels'])
        preds = np.array(metrics['predictions'])
        probs = np.array(metrics['probabilities'])
        
        # Generate visualizations
        print("\nGenerating visualizations...")
        self.plot_confusion_matrix(labels, preds)
        self.plot_roc_curves(labels, probs)
        self.plot_per_class_metrics(metrics)
        
        # Error analysis
        self.analyze_errors(labels, preds, probs)
        
        # Classification report
        self.generate_classification_report(labels, preds)
        
        # Save metrics
        metrics_to_save = {
            'accuracy': metrics['accuracy'],
            'precision': metrics['precision'],
            'recall': metrics['recall'],
            'f1_score': metrics['f1_score'],
            'per_class_precision': metrics['per_class_precision'],
            'per_class_recall': metrics['per_class_recall'],
            'per_class_f1': metrics['per_class_f1']
        }
        
        if self.config.TTA_ENABLE:
            metrics_to_save.update({
                'accuracy_tta': tta_metrics['accuracy_tta'],
                'precision_tta': tta_metrics['precision_tta'],
                'recall_tta': tta_metrics['recall_tta'],
                'f1_score_tta': tta_metrics['f1_score_tta']
            })
        
        with open(os.path.join(self.output_dir, 'metrics.json'), 'w') as f:
            json.dump(metrics_to_save, f, indent=4)
        
        print("\n" + "="*70)
        print(f"Evaluation complete! Results saved to {self.output_dir}")
        print("="*70 + "\n")
        
        return metrics


def load_best_model(config: Config, checkpoint_path: str = None) -> nn.Module:
    """Load the best trained model"""
    model = create_model(
        num_classes=config.NUM_CLASSES,
        img_size=config.IMG_SIZE,
        pretrained_backbone=True
    )
    
    if checkpoint_path is None:
        checkpoint_path = os.path.join(config.SAVE_DIR, 'best_model.pth')
    
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=config.DEVICE)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded model from {checkpoint_path}")
        print(f"Model was trained for {checkpoint['epoch']} epochs")
        print(f"Best validation accuracy: {checkpoint['best_val_acc']:.2f}%")
    else:
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        print("Using randomly initialized model")
    
    model.to(config.DEVICE)
    model.eval()
    
    return model


if __name__ == "__main__":
    from torchvision import transforms
    
    # Load configuration
    config = Config()
    
    # Load model
    print("Loading model...")
    model = load_best_model(config)
    
    # Load test data
    print("Loading test data...")
    _, _, test_loader, _ = create_dataloaders(
        data_root=config.DATA_ROOT,
        batch_size=config.BATCH_SIZE,
        num_classes=config.NUM_CLASSES,
        img_size=config.IMG_SIZE,
        num_workers=config.NUM_WORKERS
    )
    
    # Create evaluator
    device = torch.device(config.DEVICE)
    evaluator = Evaluator(model, config, test_loader, device)
    
    # Run comprehensive evaluation
    metrics = evaluator.evaluate_comprehensive()
    
    # Check if accuracy target is met
    if metrics['accuracy'] >= 98.0:
        print("\n" + "🎉" * 30)
        print(f"TARGET ACHIEVED! Test Accuracy: {metrics['accuracy']:.2f}% >= 98%")
        print("🎉" * 30 + "\n")
    else:
        print(f"\nTest Accuracy: {metrics['accuracy']:.2f}%")
        print(f"Gap to target: {98.0 - metrics['accuracy']:.2f}%")
