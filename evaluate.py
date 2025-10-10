"""
Evaluation and Visualization Script for IP102 Model
"""

import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os
from tqdm import tqdm

from config import Config
from model import create_model
from dataset import get_dataloaders
from losses import calculate_metrics

class ModelEvaluator:
    """Comprehensive model evaluation class"""
    def __init__(self, config, checkpoint_path=None):
        self.config = config
        self.device = config.DEVICE
        
        # Load model
        self.model = create_model(config).to(self.device)
        if checkpoint_path:
            self.load_checkpoint(checkpoint_path)
        
        # Load data
        _, _, self.test_loader, _ = get_dataloaders(config)
        
        # Create results directory
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
    
    def load_checkpoint(self, checkpoint_path):
        """Load model from checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    
    def evaluate_model(self):
        """Comprehensive model evaluation"""
        self.model.eval()
        
        all_predictions = []
        all_targets = []
        all_probabilities = []
        all_attention_maps = []
        all_saliency_maps = []
        all_occlusion_maps = []
        
        with torch.no_grad():
            for data, target in tqdm(self.test_loader, desc='Evaluating'):
                data, target = data.to(self.device), target.to(self.device)
                
                # Forward pass
                outputs = self.model(data)
                logits = outputs['logits']
                probabilities = F.softmax(logits, dim=1)
                predictions = torch.argmax(logits, dim=1)
                
                # Store results
                all_predictions.extend(predictions.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                
                # Store attention maps
                if 'saliency_map' in outputs:
                    all_saliency_maps.extend(outputs['saliency_map'].cpu().numpy())
                if 'occlusion_map' in outputs:
                    all_occlusion_maps.extend(outputs['occlusion_map'].cpu().numpy())
        
        # Convert to numpy arrays
        all_predictions = np.array(all_predictions)
        all_targets = np.array(all_targets)
        all_probabilities = np.array(all_probabilities)
        
        # Calculate metrics
        metrics = calculate_metrics(all_predictions, all_targets, self.config.NUM_CLASSES)
        
        return {
            'predictions': all_predictions,
            'targets': all_targets,
            'probabilities': all_probabilities,
            'metrics': metrics,
            'saliency_maps': all_saliency_maps if all_saliency_maps else None,
            'occlusion_maps': all_occlusion_maps if all_occlusion_maps else None
        }
    
    def plot_confusion_matrix(self, predictions, targets, save_path=None):
        """Plot confusion matrix"""
        cm = confusion_matrix(targets, predictions)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=[f'Class {i}' for i in range(self.config.NUM_CLASSES)],
                   yticklabels=[f'Class {i}' for i in range(self.config.NUM_CLASSES)])
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_class_distribution(self, targets, predictions, save_path=None):
        """Plot class distribution and accuracy"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Class distribution
        unique, counts = np.unique(targets, return_counts=True)
        ax1.bar(unique, counts, alpha=0.7, color='skyblue')
        ax1.set_xlabel('Class')
        ax1.set_ylabel('Count')
        ax1.set_title('Class Distribution in Test Set')
        ax1.set_xticks(unique)
        
        # Per-class accuracy
        class_accuracies = []
        for class_id in range(self.config.NUM_CLASSES):
            class_mask = targets == class_id
            if np.sum(class_mask) > 0:
                class_acc = np.mean(predictions[class_mask] == targets[class_mask])
                class_accuracies.append(class_acc)
            else:
                class_accuracies.append(0.0)
        
        ax2.bar(range(self.config.NUM_CLASSES), class_accuracies, alpha=0.7, color='lightcoral')
        ax2.set_xlabel('Class')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Per-Class Accuracy')
        ax2.set_xticks(range(self.config.NUM_CLASSES))
        ax2.set_ylim(0, 1)
        
        # Add accuracy values on bars
        for i, acc in enumerate(class_accuracies):
            ax2.text(i, acc + 0.01, f'{acc:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_training_history(self, history, save_path=None):
        """Plot training history"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Accuracy
        axes[0, 0].plot(history['train_acc'], label='Train', color='blue')
        axes[0, 0].plot(history['val_acc'], label='Validation', color='red')
        axes[0, 0].set_title('Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        # Loss
        axes[0, 1].plot(history['train_total_loss'], label='Train', color='blue')
        axes[0, 1].plot(history['val_total_loss'], label='Validation', color='red')
        axes[0, 1].set_title('Total Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Focal Loss
        if 'train_focal_loss' in history:
            axes[1, 0].plot(history['train_focal_loss'], label='Train', color='blue')
            axes[1, 0].plot(history['val_focal_loss'], label='Validation', color='red')
            axes[1, 0].set_title('Focal Loss')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # Learning Rate
        if 'lr' in history:
            axes[1, 1].plot(history['lr'], color='green')
            axes[1, 1].set_title('Learning Rate')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('Learning Rate')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def visualize_attention_maps(self, data_loader, num_samples=5, save_path=None):
        """Visualize attention maps for sample images"""
        self.model.eval()
        
        # Get sample images
        sample_data, sample_targets = next(iter(data_loader))
        sample_data = sample_data[:num_samples].to(self.device)
        sample_targets = sample_targets[:num_samples]
        
        with torch.no_grad():
            # Get attention maps
            attention_info = self.model.get_attention_maps(sample_data)
            attention_maps = attention_info['attention_maps']
            saliency_maps = attention_info['saliency_map']
            occlusion_maps = attention_info['occlusion_map']
        
        # Create visualization
        fig, axes = plt.subplots(num_samples, 4, figsize=(20, 4*num_samples))
        if num_samples == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(num_samples):
            # Original image
            img = sample_data[i].cpu().permute(1, 2, 0)
            img = (img - img.min()) / (img.max() - img.min())  # Normalize to [0, 1]
            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f'Original (Class {sample_targets[i]})')
            axes[i, 0].axis('off')
            
            # Saliency map
            saliency = saliency_maps[i, 0].cpu().numpy()
            axes[i, 1].imshow(saliency, cmap='hot')
            axes[i, 1].set_title('Saliency Map')
            axes[i, 1].axis('off')
            
            # Occlusion map
            occlusion = occlusion_maps[i, 0].cpu().numpy()
            axes[i, 2].imshow(occlusion, cmap='viridis')
            axes[i, 2].set_title('Occlusion Map')
            axes[i, 2].axis('off')
            
            # Attention map (from first attention block)
            if attention_maps:
                attn = attention_maps[0][i, 0].cpu().numpy()  # First head of first block
                axes[i, 3].imshow(attn, cmap='Blues')
                axes[i, 3].set_title('Attention Map')
                axes[i, 3].axis('off')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_report(self, results, save_path=None):
        """Generate comprehensive evaluation report"""
        metrics = results['metrics']
        
        report = f"""
IP102 Hybrid Pooled MultiHead Attention Model - Evaluation Report
================================================================

OVERALL PERFORMANCE:
- Test Accuracy: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)
- Macro Precision: {metrics['macro_precision']:.4f}
- Macro Recall: {metrics['macro_recall']:.4f}
- Macro F1-Score: {metrics['macro_f1']:.4f}
- Weighted Precision: {metrics['weighted_precision']:.4f}
- Weighted Recall: {metrics['weighted_recall']:.4f}
- Weighted F1-Score: {metrics['weighted_f1']:.4f}

PER-CLASS PERFORMANCE:
"""
        
        for i in range(self.config.NUM_CLASSES):
            report += f"Class {i}:\n"
            report += f"  Precision: {metrics['precision'][i]:.4f}\n"
            report += f"  Recall: {metrics['recall'][i]:.4f}\n"
            report += f"  F1-Score: {metrics['f1'][i]:.4f}\n"
            report += f"  Support: {metrics['support'][i]}\n\n"
        
        report += f"""
CONFUSION MATRIX:
{metrics['confusion_matrix']}

MODEL ARCHITECTURE:
- Model: Hybrid Pooled MultiHead Attention
- Embedding Dimension: {self.config.EMBED_DIM}
- Number of Heads: {self.config.NUM_HEADS}
- Number of Layers: {self.config.NUM_LAYERS}
- Image Size: {self.config.IMAGE_SIZE}x{self.config.IMAGE_SIZE}
- Number of Classes: {self.config.NUM_CLASSES}

TRAINING CONFIGURATION:
- Epochs: {self.config.EPOCHS}
- Batch Size: {self.config.BATCH_SIZE}
- Learning Rate: {self.config.LEARNING_RATE}
- Weight Decay: {self.config.WEIGHT_DECAY}
- Dropout: {self.config.DROPOUT}
"""
        
        print(report)
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write(report)
        
        return report

def main():
    """Main evaluation function"""
    config = Config()
    
    # Create evaluator
    evaluator = ModelEvaluator(config)
    
    # Run evaluation
    print("Running comprehensive evaluation...")
    results = evaluator.evaluate_model()
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Test Accuracy: {results['metrics']['accuracy']:.4f}")
    print(f"Macro F1-Score: {results['metrics']['macro_f1']:.4f}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    
    # Confusion matrix
    evaluator.plot_confusion_matrix(
        results['predictions'], 
        results['targets'],
        save_path=os.path.join(config.RESULTS_DIR, 'confusion_matrix.png')
    )
    
    # Class distribution and accuracy
    evaluator.plot_class_distribution(
        results['targets'],
        results['predictions'],
        save_path=os.path.join(config.RESULTS_DIR, 'class_distribution.png')
    )
    
    # Generate report
    report = evaluator.generate_report(
        results,
        save_path=os.path.join(config.RESULTS_DIR, 'evaluation_report.txt')
    )
    
    print(f"\nResults saved to {config.RESULTS_DIR}")
    
    return results

if __name__ == "__main__":
    main()