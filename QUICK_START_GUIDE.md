# 🚀 Quick Start Guide - Pest Classification System

## 📋 Complete File List

Your pest classification system includes these files:

```
pest-classification/
├── 📦 requirements.txt           # All dependencies
├── 🔧 cuda_check.py             # CUDA verification
├── 📊 dataset.py                # Dataset loading & augmentation
├── 🧠 model.py                  # Model architectures
├── 🏋️ train.py                  # Training script
├── 📈 evaluate.py               # Evaluation & metrics
├── ⚙️ config.py                 # Configuration management
├── 🎯 run_pipeline.py           # Complete automation
├── 📖 README.md                 # Detailed documentation
├── 📝 QUICK_START_GUIDE.md      # This file
└── .vscode/
    └── launch.json              # VS Code debug configs
```

## ⚡ 3-Step Quick Start

### Step 1: Setup (5 minutes)
```bash
# Install dependencies
pip install -r requirements.txt

# Verify CUDA setup
python cuda_check.py
```

### Step 2: Run Complete Pipeline (3-6 hours)
```bash
# Automated training + evaluation
python run_pipeline.py --data_dir "D:\Thesis-I\Dataset" --model_type efficientnetv2
```

### Step 3: Check Results
- **Model**: `D:\Thesis-I\Dataset\models\best_model.pth`
- **Dashboard**: `evaluation_results\evaluation_dashboard.html`
- **Metrics**: Console output + CSV files

## 🎯 Expected Results

| Metric | Target | Expected |
|--------|--------|----------|
| **Accuracy** | >99% | 99.2%+ |
| **F1-Score** | >98% | 98.5%+ |
| **Training Time** | 3-6 hours | 4 hours |
| **GPU Memory** | <8GB | ~6GB |

## 🔧 VS Code Integration

### Run Configurations (F5)
1. **CUDA Check** - Verify GPU setup
2. **Train EfficientNetV2** - Start training
3. **Evaluate Model** - Test performance
4. **Run Complete Pipeline** - Full automation

### Terminal Commands
```bash
# Quick training test (10 epochs)
python train.py --data_dir "D:\Thesis-I\Dataset" --model_type efficientnetv2 --epochs 10

# Full training (100 epochs)
python train.py --data_dir "D:\Thesis-I\Dataset" --model_type efficientnetv2 --epochs 100

# Evaluation only
python evaluate.py --data_dir "D:\Thesis-I\Dataset" --model_path "D:\Thesis-I\Dataset\models\best_model.pth" --model_type efficientnetv2
```

## 🏆 Model Recommendations

### 🥇 EfficientNetV2 (Recommended)
- **Best balance** of speed and accuracy
- **Memory efficient** for RTX 3050
- **Expected accuracy**: 99.2%+
- **Training time**: ~4 hours

### 🥈 ConvNeXt
- **Modern ConvNet** architecture
- **Good performance** with lower memory
- **Expected accuracy**: 99.0%+
- **Training time**: ~5 hours

### 🥉 Swin Transformer
- **Cutting-edge** Vision Transformer
- **Highest potential** accuracy
- **Expected accuracy**: 99.1%+
- **Training time**: ~6 hours

## 🛠️ Troubleshooting

### Common Issues & Solutions

**❌ CUDA not detected**
```bash
# Install CUDA-enabled PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**❌ Out of memory**
```bash
# Reduce batch size
python train.py --batch_size 16 --model_type efficientnetv2
```

**❌ Dataset not found**
- Check path: `D:\Thesis-I\Dataset`
- Verify structure: `classification/train/1/`, `classification/val/1/`, etc.

**❌ Slow training**
- Ensure CUDA is enabled
- Check GPU utilization with `nvidia-smi`
- Reduce `num_workers` if CPU bottleneck

## 📊 Monitoring Training

### Real-time Monitoring
- **Progress bars** show epoch progress
- **Loss/accuracy** displayed per epoch
- **GPU memory** usage tracked
- **Early stopping** prevents overfitting

### Output Files
- `training_history.png` - Loss/accuracy curves
- `best_model.pth` - Best model checkpoint
- `training_results.json` - Complete metrics

## 🎉 Success Indicators

✅ **CUDA Check Passes** - GPU ready  
✅ **Dataset Loads** - Data pipeline working  
✅ **Training Starts** - Loss decreasing  
✅ **Validation Improves** - Accuracy increasing  
✅ **>99% Achieved** - Target reached!  
✅ **Model Saved** - Ready for deployment  

## 📞 Quick Help

### Performance Issues
```bash
# Check GPU status
nvidia-smi

# Monitor training
python train.py --model_type efficientnetv2 --epochs 10  # Quick test

# Verify setup
python config.py  # Check configuration
```

### File Locations
- **Models**: `D:\Thesis-I\Dataset\models\`
- **Results**: `evaluation_results\`
- **Logs**: Console output
- **Plots**: PNG files in respective directories

---

## 🚀 Ready to Start?

1. **Verify CUDA**: `python cuda_check.py`
2. **Run Pipeline**: `python run_pipeline.py --data_dir "D:\Thesis-I\Dataset"`
3. **Check Results**: Open `evaluation_results\evaluation_dashboard.html`

**Target: >99% accuracy in 4-6 hours!** 🎯