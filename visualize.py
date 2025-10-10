"""
Attention Visualization and Model Interpretation Tools
Visualize attention maps and model decisions
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import cv2
import os
from typing import List, Tuple, Optional
from torchvision import transforms

from model import create_model
from config import Config


class AttentionVisualizer:
    """
    Visualize attention maps and model interpretations
    """
    def __init__(self, 
                 model: nn.Module,
                 config: Config,
                 device: torch.device):
        self.model = model
        self.config = config
        self.device = device
        
        # Create output directory
        self.output_dir = config.VIS_DIR
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Image transforms
        self.transform = transforms.Compose([
            transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        self.inv_normalize = transforms.Normalize(
            mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
            std=[1/0.229, 1/0.224, 1/0.225]
        )
    
    def load_and_preprocess_image(self, image_path: str) -> Tuple[torch.Tensor, np.ndarray]:
        """Load and preprocess image"""
        # Load original image
        image = Image.open(image_path).convert('RGB')
        original = np.array(image)
        
        # Preprocess for model
        image_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        return image_tensor, original
    
    def get_attention_maps(self, image_tensor: torch.Tensor) -> List[torch.Tensor]:
        """Extract attention maps from model"""
        self.model.eval()
        
        with torch.no_grad():
            attention_maps = self.model.get_attention_maps(image_tensor)
        
        return attention_maps
    
    def visualize_attention_heads(self, 
                                  image_path: str,
                                  save_name: str = 'attention_heads'):
        """Visualize individual attention heads"""
        image_tensor, original = self.load_and_preprocess_image(image_path)
        attention_maps = self.get_attention_maps(image_tensor)
        
        # Process first attention map (from first block)
        if len(attention_maps) > 0:
            attn = attention_maps[0][0]  # First sample, first block
            num_heads = attn.shape[0]
            
            # Create grid of attention heads
            fig, axes = plt.subplots(2, num_heads // 2, figsize=(20, 8))
            axes = axes.flatten()
            
            for head_idx in range(num_heads):
                # Get attention for this head (average over queries)
                head_attn = attn[head_idx].mean(0).cpu().numpy()
                
                # Reshape to 2D if needed
                size = int(np.sqrt(len(head_attn)))
                head_attn = head_attn.reshape(size, size)
                
                # Resize to image size
                head_attn = cv2.resize(head_attn, (original.shape[1], original.shape[0]))
                
                # Normalize
                head_attn = (head_attn - head_attn.min()) / (head_attn.max() - head_attn.min() + 1e-8)
                
                # Plot
                axes[head_idx].imshow(original)
                axes[head_idx].imshow(head_attn, cmap='jet', alpha=0.5)
                axes[head_idx].set_title(f'Head {head_idx+1}', fontsize=10)
                axes[head_idx].axis('off')
            
            plt.suptitle('Multi-Head Attention Visualization', fontsize=16, fontweight='bold')
            plt.tight_layout()
            
            save_path = os.path.join(self.output_dir, f'{save_name}.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Attention heads visualization saved to {save_path}")
    
    def visualize_attention_layers(self,
                                   image_path: str,
                                   save_name: str = 'attention_layers'):
        """Visualize attention across different layers"""
        image_tensor, original = self.load_and_preprocess_image(image_path)
        attention_maps = self.get_attention_maps(image_tensor)
        
        num_layers = len(attention_maps)
        
        if num_layers == 0:
            print("No attention maps available")
            return
        
        fig, axes = plt.subplots(1, num_layers + 1, figsize=(4 * (num_layers + 1), 4))
        
        # Original image
        axes[0].imshow(original)
        axes[0].set_title('Original', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        # Each layer
        for layer_idx, attn_map in enumerate(attention_maps):
            # Average over batch, heads, and queries
            attn = attn_map[0].mean((0, 1)).cpu().numpy()
            
            # Reshape to 2D
            size = int(np.sqrt(len(attn)))
            attn = attn.reshape(size, size)
            
            # Resize to image size
            attn = cv2.resize(attn, (original.shape[1], original.shape[0]))
            
            # Normalize
            attn = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)
            
            # Plot
            axes[layer_idx + 1].imshow(original)
            axes[layer_idx + 1].imshow(attn, cmap='jet', alpha=0.6)
            axes[layer_idx + 1].set_title(f'Layer {layer_idx+1}', fontsize=12, fontweight='bold')
            axes[layer_idx + 1].axis('off')
        
        plt.suptitle('Attention Maps Across Layers', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, f'{save_name}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Layer attention visualization saved to {save_path}")
    
    def visualize_grad_cam(self,
                          image_path: str,
                          target_class: Optional[int] = None,
                          save_name: str = 'grad_cam'):
        """Generate Grad-CAM visualization"""
        image_tensor, original = self.load_and_preprocess_image(image_path)
        
        self.model.eval()
        
        # Forward pass
        features = []
        def hook_fn(module, input, output):
            features.append(output)
        
        # Register hook on last conv layer
        last_conv = None
        for name, module in self.model.named_modules():
            if isinstance(module, nn.Conv2d):
                last_conv = module
        
        if last_conv is None:
            print("No convolutional layer found")
            return
        
        handle = last_conv.register_forward_hook(hook_fn)
        
        # Forward pass
        output = self.model(image_tensor)
        
        if target_class is None:
            target_class = output.argmax(1).item()
        
        # Backward pass
        self.model.zero_grad()
        target_score = output[0, target_class]
        target_score.backward()
        
        # Get gradients and features
        gradients = last_conv.weight.grad
        feature_map = features[0]
        
        # Calculate weights
        weights = gradients.mean(dim=(2, 3), keepdim=True)
        
        # Generate CAM
        cam = (weights * feature_map).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().detach().numpy()
        
        # Resize to image size
        cam = cv2.resize(cam, (original.shape[1], original.shape[0]))
        
        # Normalize
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        # Create heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        
        # Superimpose
        superimposed = heatmap * 0.4 + original * 0.6
        superimposed = superimposed.astype(np.uint8)
        
        # Plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(original)
        axes[0].set_title('Original Image', fontsize=12, fontweight='bold')
        axes[0].axis('off')
        
        axes[1].imshow(heatmap)
        axes[1].set_title(f'Grad-CAM (Class {target_class})', fontsize=12, fontweight='bold')
        axes[1].axis('off')
        
        axes[2].imshow(superimposed)
        axes[2].set_title('Superimposed', fontsize=12, fontweight='bold')
        axes[2].axis('off')
        
        plt.suptitle('Gradient-weighted Class Activation Mapping', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, f'{save_name}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        handle.remove()
        
        print(f"Grad-CAM visualization saved to {save_path}")
    
    def visualize_feature_maps(self,
                              image_path: str,
                              layer_name: str = 'final_fusion',
                              save_name: str = 'feature_maps'):
        """Visualize intermediate feature maps"""
        image_tensor, original = self.load_and_preprocess_image(image_path)
        
        self.model.eval()
        
        # Extract features
        features = []
        def hook_fn(module, input, output):
            features.append(output)
        
        # Find target layer
        target_layer = None
        for name, module in self.model.named_modules():
            if layer_name in name:
                target_layer = module
                break
        
        if target_layer is None:
            print(f"Layer {layer_name} not found")
            return
        
        handle = target_layer.register_forward_hook(hook_fn)
        
        # Forward pass
        with torch.no_grad():
            _ = self.model(image_tensor)
        
        # Get feature maps
        feature_map = features[0][0].cpu().numpy()  # First sample
        num_features = min(16, feature_map.shape[0])  # Show first 16 features
        
        # Create grid
        fig, axes = plt.subplots(4, 4, figsize=(16, 16))
        axes = axes.flatten()
        
        for i in range(num_features):
            feat = feature_map[i]
            
            # Normalize
            feat = (feat - feat.min()) / (feat.max() - feat.min() + 1e-8)
            
            axes[i].imshow(feat, cmap='viridis')
            axes[i].set_title(f'Feature {i+1}', fontsize=10)
            axes[i].axis('off')
        
        # Hide unused subplots
        for i in range(num_features, 16):
            axes[i].axis('off')
        
        plt.suptitle(f'Feature Maps from {layer_name}', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, f'{save_name}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        handle.remove()
        
        print(f"Feature maps visualization saved to {save_path}")
    
    def visualize_prediction(self,
                           image_path: str,
                           save_name: str = 'prediction'):
        """Visualize model prediction with confidence"""
        image_tensor, original = self.load_and_preprocess_image(image_path)
        
        self.model.eval()
        
        with torch.no_grad():
            output = self.model(image_tensor)
            probs = F.softmax(output, dim=1)[0]
        
        pred_class = probs.argmax().item()
        pred_confidence = probs[pred_class].item()
        
        # Create figure
        fig = plt.figure(figsize=(12, 5))
        
        # Image
        ax1 = plt.subplot(1, 2, 1)
        ax1.imshow(original)
        ax1.set_title(f'Predicted: Class {pred_class}\nConfidence: {pred_confidence:.2%}',
                     fontsize=12, fontweight='bold')
        ax1.axis('off')
        
        # Confidence bar plot
        ax2 = plt.subplot(1, 2, 2)
        classes = [f'Class {i}' for i in range(self.config.NUM_CLASSES)]
        confidences = probs.cpu().numpy() * 100
        
        bars = ax2.barh(classes, confidences, color='steelblue')
        bars[pred_class].set_color('darkgreen')
        
        ax2.set_xlabel('Confidence (%)', fontsize=12)
        ax2.set_title('Class Probabilities', fontsize=12, fontweight='bold')
        ax2.grid(axis='x', alpha=0.3)
        
        # Add values on bars
        for i, (cls, conf) in enumerate(zip(classes, confidences)):
            ax2.text(conf + 1, i, f'{conf:.1f}%', va='center', fontsize=10)
        
        plt.suptitle('Model Prediction Analysis', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = os.path.join(self.output_dir, f'{save_name}.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Prediction visualization saved to {save_path}")
        
        return pred_class, pred_confidence
    
    def create_comprehensive_visualization(self, image_path: str, sample_name: str = 'sample'):
        """Create comprehensive visualization with all analysis types"""
        print(f"\nCreating comprehensive visualization for {image_path}")
        
        # Prediction
        pred_class, confidence = self.visualize_prediction(
            image_path, 
            save_name=f'{sample_name}_prediction'
        )
        
        # Attention layers
        self.visualize_attention_layers(
            image_path,
            save_name=f'{sample_name}_attention_layers'
        )
        
        # Attention heads
        self.visualize_attention_heads(
            image_path,
            save_name=f'{sample_name}_attention_heads'
        )
        
        # Grad-CAM
        self.visualize_grad_cam(
            image_path,
            target_class=pred_class,
            save_name=f'{sample_name}_gradcam'
        )
        
        # Feature maps
        self.visualize_feature_maps(
            image_path,
            save_name=f'{sample_name}_features'
        )
        
        print(f"\nComprehensive visualization complete for {sample_name}!")
        print(f"All visualizations saved to {self.output_dir}")


def load_model_for_visualization(config: Config, checkpoint_path: str = None) -> nn.Module:
    """Load model for visualization"""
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
    else:
        print(f"Warning: Checkpoint not found, using random initialization")
    
    model.to(config.DEVICE)
    model.eval()
    
    return model


if __name__ == "__main__":
    # Load configuration
    config = Config()
    
    # Load model
    print("Loading model...")
    model = load_model_for_visualization(config)
    
    # Create visualizer
    device = torch.device(config.DEVICE)
    visualizer = AttentionVisualizer(model, config, device)
    
    print("\nVisualization tool ready!")
    print("Use visualizer.create_comprehensive_visualization(image_path) to visualize any image")
    
    # Example usage (will fail without actual image)
    # visualizer.create_comprehensive_visualization('./sample_image.jpg', 'sample1')
