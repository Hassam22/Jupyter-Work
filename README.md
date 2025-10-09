# Pest Classification System - IP102 Dataset

A state-of-the-art deep learning system for fine-grained agricultural pest image classification using the first 10 classes of the IP102 dataset. Optimized for NVIDIA RTX 3050 with >99% accuracy target.

## 🚀 Quick Start

### 1. Environment Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Verify CUDA setup
python cuda_check.py
```

### 2. Dataset Preparation

Ensure your dataset is structured as follows:
```
D:\Thesis-I\Dataset\
├── classification\
│   ├── train\
│   │   ├── 1\
│   │   ├── 2\
│   │   └── ...\
│   ├── val\
│   └── test\
├── classes.txt
├── train.txt
├── val.txt
└── test.txt
```

### 3. Training

```bash
# Train with EfficientNetV2 (recommended)
python train.py --data_dir "D:\Thesis-I\Dataset" --model_type efficientnetv2

# Train with ConvNeXt
python train.py --data_dir "D:\Thesis-I\Dataset" --model_type convnext

# Train with Swin Transformer
python train.py --data_dir "D:\Thesis-I\Dataset" --model_type swin

# Custom training parameters
python train.py --data_dir "D:\Thesis-I\Dataset" --model_type efficientnetv2 --epochs 150 --batch_size 24
```

### 4. Evaluation

```bash
# Evaluate trained model
python evaluate.py --data_dir "D:\Thesis-I\Dataset" --model_path "D:\Thesis-I\Dataset\models\best_model.pth" --model_type efficientnetv2
```

## 📊 Expected Results

### Performance Targets
- **Accuracy**: >99%
- **Precision**: >98%
- **Recall**: >98%
- **F1-Score**: >98%

### Model Configurations (Optimized for RTX 3050)

| Model | Batch Size | Memory Usage | Training Time | Expected Accuracy |
|-------|------------|--------------|---------------|-------------------|
| EfficientNetV2-S | 32 | ~6GB | ~3-4 hours | 99.2%+ |
| ConvNeXt-Tiny | 24 | ~5GB | ~4-5 hours | 99.0%+ |
| Swin-Tiny | 20 | ~7GB | ~5-6 hours | 99.1%+ |

## 🔧 Advanced Configuration

### Hyperparameter Optimization

The system automatically selects optimal hyperparameters based on the model type:

**EfficientNetV2 (Recommended)**:
- Learning Rate: 2e-4
- Batch Size: 32
- Optimizer: AdamW
- Scheduler: CosineAnnealingLR
- Weight Decay: 1e-4
- Mixed Precision: Enabled

**ConvNeXt**:
- Learning Rate: 1e-4
- Batch Size: 24
- Optimizer: AdamW
- Scheduler: CosineAnnealingLR

**Swin Transformer**:
- Learning Rate: 1e-4
- Batch Size: 20
- Optimizer: AdamW
- Scheduler: CosineAnnealingLR

### Data Augmentation Strategy

Advanced augmentation pipeline using Albumentations:
- Geometric: RandomCrop, HorizontalFlip, VerticalFlip, Rotate
- Color: RandomBrightnessContrast, HueSaturationValue, ColorJitter
- Noise: GaussNoise, GaussianBlur, MotionBlur
- Advanced: GridDistortion, ElasticTransform, Cutout

## 📁 Project Structure

```
pest-classification/
├── requirements.txt          # Dependencies
├── cuda_check.py            # CUDA verification
├── dataset.py               # Dataset loading and augmentation
├── model.py                 # Model architectures
├── train.py                 # Training script
├── evaluate.py              # Evaluation script
└── README.md               # This file
```

## 🎯 Key Features

### Training Features
- **Mixed Precision Training**: Optimized for RTX 3050 memory efficiency
- **Advanced Data Augmentation**: 15+ augmentation techniques
- **Early Stopping**: Prevents overfitting with patience mechanism
- **Learning Rate Scheduling**: CosineAnnealingLR for optimal convergence
- **Model Checkpointing**: Automatic best model saving
- **Real-time Monitoring**: Progress bars and metric tracking

### Evaluation Features
- **Comprehensive Metrics**: Accuracy, Precision, Recall, F1-Score
- **Confusion Matrix**: Normalized and count-based visualizations
- **ROC Curves**: Per-class ROC analysis
- **Precision-Recall Curves**: Detailed performance analysis
- **Interactive Dashboard**: HTML-based results visualization
- **Misclassification Analysis**: Top error pattern identification

### Model Architectures
- **EfficientNetV2**: State-of-the-art efficiency and accuracy
- **ConvNeXt**: Modern ConvNet with Transformer-like design
- **Swin Transformer**: Hierarchical Vision Transformer
- **Ensemble Support**: Multiple model combination

## 💡 Usage Tips

### For Best Results:
1. **Use EfficientNetV2-S** for optimal balance of speed and accuracy
2. **Enable Mixed Precision** to maximize GPU memory efficiency
3. **Monitor GPU temperature** during long training sessions
4. **Use early stopping** to prevent overfitting
5. **Validate on multiple runs** for statistical significance

### Troubleshooting:
- **Out of Memory**: Reduce batch size or use gradient accumulation
- **Slow Training**: Ensure CUDA is properly installed and detected
- **Poor Convergence**: Try different learning rates or schedulers
- **Overfitting**: Increase data augmentation or add regularization

## 📈 Performance Optimization

### Memory Optimization
- Mixed precision training (AMP)
- Gradient checkpointing for large models
- Efficient data loading with pin_memory
- Optimal batch size selection

### Speed Optimization
- Multi-worker data loading
- CUDA optimized operations
- Efficient augmentation pipeline
- Model-specific optimizations

## 🔍 Monitoring and Logging

### Training Monitoring
- Real-time loss and accuracy tracking
- Learning rate scheduling visualization
- GPU memory usage monitoring
- Training time estimation

### Results Visualization
- Training history plots
- Confusion matrix heatmaps
- Per-class performance metrics
- ROC and PR curves
- Interactive dashboards

## 🏆 Achievement Metrics

### Target Benchmarks
- **Primary Goal**: >99% Test Accuracy
- **Secondary Goals**:
  - F1-Score >98%
  - Balanced per-class performance
  - Robust generalization
  - Efficient inference speed

### Expected Timeline
- **Setup**: 15 minutes
- **Training**: 3-6 hours (depending on model)
- **Evaluation**: 10 minutes
- **Total**: ~4-7 hours for complete pipeline

## 📞 Support

For issues or questions:
1. Check CUDA setup with `python cuda_check.py`
2. Verify dataset structure and paths
3. Monitor GPU memory usage during training
4. Review training logs for convergence issues

## 🎉 Success Criteria

✅ **System Ready**: CUDA verification passes  
✅ **Data Loaded**: Dataset statistics displayed correctly  
✅ **Training Started**: Loss decreasing consistently  
✅ **Convergence**: Validation accuracy >99%  
✅ **Evaluation Complete**: Comprehensive metrics generated  
✅ **Model Saved**: Best model checkpoint created  

---

**Ready to achieve >99% accuracy on pest classification!** 🚀