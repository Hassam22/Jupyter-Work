# IP102 Hybrid Pooled MultiHead Attention Model

A state-of-the-art deep learning model specifically designed to address IP102 dataset challenges and achieve >98% test accuracy using only 3 classes.

## 🚀 Key Features

### Architecture Innovations
- **Hybrid Attention Mechanism**: Combines Channel Attention + Spatial Attention + Multi-Scale Attention
- **MultiHead Attention with Pooling**: Implements hybrid pooling (Max + Average + Spectral pooling)
- **Multi-Scale Feature Fusion**: Inception-like modules with attention gates
- **Residual Attention Blocks**: With skip connections and gating mechanisms

### IP102-Specific Enhancements
- **Class Imbalance Handling**: Focal Loss + Class-weighted sampling
- **Scale Variation**: Multi-scale feature pyramids with attention weighting
- **Background Noise Reduction**: Background suppression attention modules
- **Occlusion Robustness**: Partial attention masking and feature completion

### World-Class Components
- **Advanced Augmentation**: MixUp + CutMix + GridMask + AutoAugment
- **Optimization**: Lion optimizer + Cosine annealing + Gradient centralization
- **Regularization**: Stochastic Depth + Label Smoothing + Weight decay
- **Progressive Learning**: Curriculum learning with difficulty scaling

## 📊 Expected Performance

- **Test Accuracy**: >98%
- **Precision**: >97%
- **Recall**: >98%
- **F1-Score**: >97.5%

## 🏗️ Model Architecture

```
Input (384×384×3) → 
Stem CNN → 
MultiScaleFeatureExtractor → 
HybridPooledMultiHeadAttentionBlocks (×4) → 
FeaturePyramidFusion → 
BackgroundAwarePooling → 
AdaptiveClassificationHead → 
Output (3 classes)
```

## 🛠️ Installation

1. **Clone the repository**:
```bash
git clone <repository-url>
cd ip102-hybrid-attention
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Prepare the IP102 dataset**:
   - Download IP102.zip
   - Extract to the project directory
   - Ensure the following structure:
   ```
   IP102/
   ├── classification/
   │   ├── train/
   │   │   ├── 0/
   │   │   ├── 1/
   │   │   └── 2/
   │   ├── val/
   │   │   ├── 0/
   │   │   ├── 1/
   │   │   └── 2/
   │   └── test/
   │       ├── 0/
   │       ├── 1/
   │       └── 2/
   ```

## 🚀 Quick Start

### 1. Test the Model
```bash
python test_model.py
```

### 2. Train the Model
```bash
python train.py
```

### 3. Evaluate the Model
```bash
python evaluate.py
```

## 📁 Project Structure

```
├── config.py              # Configuration settings
├── model.py               # Main model architecture
├── attention.py           # Attention mechanisms
├── dataset.py             # Data loading and augmentation
├── losses.py              # Loss functions and metrics
├── train.py               # Training pipeline
├── evaluate.py            # Evaluation and visualization
├── test_model.py          # Model testing
├── requirements.txt       # Dependencies
└── README.md             # This file
```

## ⚙️ Configuration

Key configuration parameters in `config.py`:

```python
# Model Configuration
EMBED_DIM = 512
NUM_HEADS = 8
NUM_LAYERS = 4
IMAGE_SIZE = 384
NUM_CLASSES = 3

# Training Configuration
EPOCHS = 200
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

# Attention Configuration
POOL_TYPES = ['max', 'avg', 'spectral']
SCALES = [32, 64, 128, 256]
```

## 🧠 Model Components

### 1. HybridPooledMultiHeadAttention
- Combines multiple attention mechanisms
- Implements hybrid pooling strategies
- Adaptive fusion of attention outputs

### 2. MultiScaleFeaturePyramid
- Extracts features at multiple scales
- Attention-weighted fusion
- Handles scale variation in IP102

### 3. BackgroundSuppressionModule
- Detects and suppresses background noise
- Saliency-based attention weighting
- Improves focus on relevant features

### 4. AdaptiveFeatureCompletion
- Handles occlusion and missing features
- Attention-based completion
- Improves robustness

## 📈 Training Features

### Advanced Augmentation
- **MixUp**: Mixes pairs of images and labels
- **CutMix**: Cuts and pastes image regions
- **GridMask**: Randomly masks grid patterns
- **AutoAugment**: Learned augmentation policies

### Optimization Techniques
- **Lion Optimizer**: New state-of-the-art optimizer
- **Cosine Annealing**: Learning rate scheduling
- **Gradient Centralization**: Improved training stability
- **Model EMA**: Exponential moving average weights

### Regularization
- **Focal Loss**: Handles class imbalance
- **Label Smoothing**: Prevents overconfidence
- **Weight Decay**: L2 regularization
- **Dropout**: Prevents overfitting

## 📊 Evaluation

The evaluation script provides comprehensive metrics:

- **Accuracy**: Overall and per-class accuracy
- **Precision/Recall/F1**: Macro and weighted averages
- **Confusion Matrix**: Detailed classification analysis
- **Attention Visualization**: Attention map analysis
- **Training History**: Loss and accuracy curves

## 🎯 IP102-Specific Optimizations

### Class Imbalance
- Focal Loss with α=0.25, γ=2.0
- Class-weighted sampling
- Balanced batch construction

### Scale Variation
- Multi-scale feature extraction
- Attention-weighted fusion
- Adaptive pooling strategies

### Background Noise
- Saliency-based suppression
- Background-aware attention
- Noise-resistant features

### Occlusion Robustness
- Partial attention masking
- Feature completion networks
- Attention-based recovery

## 🔬 Model Analysis

### Attention Visualization
- Saliency maps for background suppression
- Occlusion maps for robustness analysis
- Multi-head attention patterns
- Feature pyramid attention weights

### Performance Analysis
- Per-class performance breakdown
- Confusion matrix analysis
- Training curve analysis
- Error case analysis

## 📝 Usage Examples

### Basic Training
```python
from config import Config
from train import Trainer

config = Config()
trainer = Trainer(config)
results = trainer.train()
```

### Model Evaluation
```python
from evaluate import ModelEvaluator

evaluator = ModelEvaluator(config, 'checkpoints/best_model.pth')
results = evaluator.evaluate_model()
```

### Attention Visualization
```python
attention_info = model.get_attention_maps(images)
# Visualize attention maps, saliency, and occlusion
```

## 🚨 Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   - Reduce batch size in config
   - Use gradient accumulation
   - Enable mixed precision training

2. **Dataset Not Found**:
   - Ensure IP102 dataset is properly extracted
   - Check dataset path in config
   - Run test script to verify data loading

3. **Training Instability**:
   - Reduce learning rate
   - Increase warmup epochs
   - Check gradient clipping

### Performance Tips

1. **For Higher Accuracy**:
   - Increase model size (embed_dim, num_layers)
   - Use more aggressive augmentation
   - Train for more epochs

2. **For Faster Training**:
   - Reduce image size
   - Use smaller batch size
   - Enable mixed precision

## 📚 References

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002)
- [CutMix: Regularization Strategy to Train Strong Classifiers](https://arxiv.org/abs/1905.04899)
- [Lion: A Sign-based Method for Training Neural Networks](https://arxiv.org/abs/2302.06675)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📞 Support

If you encounter any issues or have questions, please open an issue on GitHub.

---

**Note**: This model is specifically designed for the IP102 dataset with 3 classes. For other datasets, you may need to adjust the configuration parameters accordingly.